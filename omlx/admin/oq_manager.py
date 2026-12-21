# SPDX-License-Identifier: Apache-2.0
"""oQ Quantization task manager for the admin panel.

Manages quantization tasks with progress tracking, following the same pattern
as hf_downloader.py (DownloadTask / HFDownloader).
"""

import asyncio
import contextvars
import enum
import fcntl
import functools
import hashlib
import json
import logging
import os
import shutil
import time
import threading
from contextlib import asynccontextmanager, contextmanager
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, TextIO

try:
    import mlx.core as mx

    from ..oqh import targets as oqh_targets
    from ..patches.inkling2.dspark import bundled_inkling2_dspark_path

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from ..model_discovery import _decode_hf_cache_model_id, _has_vision_subconfig
from ..model_settings import is_qwen4_exp_model_type
from ..oq import _OQH_BUILD_KEY, source_config
from ..oqh import format as oqh_format

logger = logging.getLogger(__name__)


class _QuantCancelled(Exception):
    """Raised by progress callback when task is cancelled."""

    pass


class _QuantPaused(BaseException):
    pass


class QuantStatus(str, enum.Enum):
    """Status of a quantization task."""

    PAUSING = "pausing"
    PAUSED = "paused"
    PENDING = "pending"
    LOADING = "loading"
    QUANTIZING = "quantizing"
    SAVING = "saving"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_ACTIVE_STATUSES = {
    QuantStatus.PAUSING,
    QuantStatus.PENDING,
    QuantStatus.LOADING,
    QuantStatus.QUANTIZING,
    QuantStatus.SAVING,
}


@dataclass
class QuantTask:
    """Represents a single oQ quantization task."""

    task_id: str
    model_name: str
    model_path: str
    oq_level: float
    output_name: str
    output_path: str
    status: QuantStatus = QuantStatus.PENDING
    progress: float = 0.0
    phase: str = ""
    progress_detail: str = ""
    progress_meta: dict = field(default_factory=dict)
    error: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    completed_at: float = 0.0
    source_size: int = 0
    output_size: int = 0
    group_size: int = 64
    sensitivity_model_path: str = ""
    text_only: bool = False
    dtype: str = "bfloat16"
    preserve_mtp: bool = False
    auto_proxy_sensitivity: bool = True
    enhanced: bool = False
    imatrix_cache_path: str = ""
    imatrix_reuse_cache: bool = True
    imatrix_strict: bool = False
    imatrix_num_samples: int = 128
    imatrix_seq_length: int = 512
    mtp_assistant_model_path: str = ""
    preserve_ngram_table: bool = False
    hadamard: bool = False
    durable_checkpoint: bool = False
    search_helpers: tuple[str, ...] = ()
    trust_remote_code: bool = False
    pause_reason: str = ""

    @property
    def variant(self) -> str:
        return "h" if self.hadamard else ("e" if self.enhanced else "")

    def to_dict(self) -> dict:
        """Serialize task to JSON-compatible dict."""
        return {
            "task_id": self.task_id,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "oq_level": self.oq_level,
            "output_name": self.output_name,
            "output_path": self.output_path,
            "status": self.status.value,
            "progress": round(self.progress, 1),
            "phase": self.phase,
            "progress_detail": self.progress_detail,
            "pause_reason": self.pause_reason,
            "progress_meta": self.progress_meta,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "source_size": self.source_size,
            "output_size": self.output_size,
            "dtype": self.dtype,
            "enhanced": self.enhanced,
            "hadamard": self.hadamard,
            "durable_checkpoint": self.durable_checkpoint,
            "imatrix_cache_path": self.imatrix_cache_path,
        }


def _dir_size(path: Path) -> int:
    """Get total size of files in a directory."""
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _format_size(size_bytes: int) -> str:
    """Format byte count as human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes / 1024**2:.1f} MB"
    else:
        return f"{size_bytes / 1024**3:.1f} GB"


def _safetensors_size(path: Path) -> int:
    """Return the source weight size supported by the streaming quantizer."""
    return sum(file.stat().st_size for file in path.glob("*.safetensors"))


def _has_source_config(path: Path) -> bool:
    return (path / "config.json").exists() or (path / "params.json").exists()


def _source_model_names(source: Path) -> tuple[str, str]:
    """Return the display name and path-safe output base for a source model."""
    if source.parent.name == "snapshots":
        decoded = _decode_hf_cache_model_id(source.parent.parent)
        if decoded is not None:
            _, source_repo_id = decoded
            # Output base is the bare repo name from the canonical "org/repo"
            # ID. The route-safe model_id keeps the double-dash org separator,
            # which huggingface_hub rejects in repo_id ("Cannot have -- or ..
            # in repo_id").
            repo_name = source_repo_id.split("/", 1)[-1]
            return source_repo_id, repo_name
    return source.name, source.name


class OQManager:
    """Manages oQ quantization tasks with async execution and progress tracking.

    Follows the same pattern as HFDownloader: semaphore-guarded sequential
    execution, polling-based progress, cooperative cancellation.
    """

    def __init__(
        self,
        model_dirs: list[str],
        on_complete: Optional[Callable] = None,
    ):
        self._model_dirs = [Path(d) for d in model_dirs]
        override = os.environ.get("OMLX_OQ_OUTPUT_ROOT")
        self._output_override = Path(override) if override else None
        self._tasks: dict[str, QuantTask] = {}
        self._active_tasks: dict[str, asyncio.Task] = {}
        self._progress_tasks: dict[str, asyncio.Task] = {}
        self._on_complete = on_complete
        self._cancelled: set[str] = set()
        self._quant_sem = asyncio.Semaphore(1)
        self.engine_pool = None
        self._owner = None
        self._waiting = set()
        self._demand = threading.Event()
        self._maintenance = threading.Event()
        self._metal_open = asyncio.Event()
        self._metal_open.set()
        self._mode = "chat_first"
        self._scheduling_file = self._output_override / ".oq-scheduling.json" if self._output_override else None
        self._parallel = threading.Event()
        if self._scheduling_file is not None:
            try:
                saved_mode = json.loads(self._scheduling_file.read_text())
                if saved_mode in ("chat_first", "parallel", "quant_first"):
                    self._mode = saved_mode
                    if saved_mode == "parallel":
                        self._parallel.set()
            except FileNotFoundError:
                pass
            except (OSError, ValueError):
                logger.warning("Cannot read saved oQ scheduling mode", exc_info=True)
        self._remote = False
        self._draining = False
        self._chats = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._pausing: set[str] = set()
        self._job_locks: dict[str, TextIO] = {}
        self._restore_output_jobs()

    @staticmethod
    def _job_dir(task: QuantTask) -> Path:
        return Path(task.output_path).parent / ".oqh-jobs" / task.task_id

    def _claim_job(self, task: QuantTask) -> bool:
        record = self._job_dir(task) / "task.json"
        try:
            stream = record.open()
        except FileNotFoundError:
            return False
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            return False
        self._job_locks[task.task_id] = stream
        return True

    def _restore_jobs(self, root: Path) -> None:
        for record in (root / ".oqh-jobs").glob("*/task.json"):
            try:
                data = json.loads(record.read_text())
                task = QuantTask(**data)
                if (
                    str(uuid.UUID(task.task_id)) != record.parent.name
                    or record.parent.resolve()
                    != root.resolve() / ".oqh-jobs" / task.task_id
                    or record.is_symlink()
                    or (record.parent / task.output_name).is_symlink()
                    or Path(task.output_name).name != task.output_name
                    or task.output_name in ("", ".", "..")
                    or not task.durable_checkpoint
                    or not task.hadamard
                ):
                    raise ValueError("Invalid checkpoint task record")
                task.output_path = str(root / task.output_name)
                if Path(task.output_path).exists():
                    continue
                task.search_helpers = tuple(task.search_helpers)
                task.status = QuantStatus.PAUSED
                task.pause_reason = "restored"
                task.phase = "Paused; resume with the original settings"
                self._tasks.setdefault(task.task_id, task)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                logger.warning("Cannot restore oQh task %s: %s", record, exc)

    def update_model_dirs(self, model_dirs: list[str]) -> None:
        """Update model directory paths."""
        self._model_dirs = [Path(d) for d in model_dirs]
        self._restore_output_jobs()

    @property
    def _output_dir(self) -> Path:
        if self._output_override is None:
            return self._model_dirs[0] if self._model_dirs else Path(".")
        root = self._output_override
        if not root.is_absolute() or not root.is_dir():
            raise ValueError(f"OMLX_OQ_OUTPUT_ROOT must be an existing absolute directory: {root}")
        return root

    def _restore_output_jobs(self) -> None:
        if self._output_override is not None:
            try:
                root = self._output_dir
            except ValueError as exc:
                logger.warning("Quantizer unavailable: %s", exc)
                return  # A disconnected quantizer disk must not block inference.
            self._restore_jobs(root)
        else:
            for root in self._model_dirs:
                self._restore_jobs(root)

    async def list_quantizable_models(self) -> tuple[list[dict], list[dict]]:
        """Scan all model dirs. Returns (source_models, all_models)."""

        def _scan() -> tuple[list[dict], list[dict]]:
            from ..model_discovery import (
                _is_readable_dir,
                _iter_readable_entries,
                _resolve_hf_cache_entry,
            )
            from ..oq import estimate_memory, validate_quantizable
            from ..utils.model_loading import (
                _checkpoint_has_mtp_weights,
                _has_mtp_heads,
            )

            source_models = []
            all_models = []
            seen: set[str] = set()

            for model_dir in self._model_dirs:
                if not model_dir.exists():
                    continue
                # Hidden entries (.Trashes, .Spotlight-V100, ...) can be
                # unreadable without Full Disk Access; skip them like
                # discover_models does so one entry can't fail the whole scan.
                for subdir in _iter_readable_entries(model_dir, "model directory"):
                    if not _is_readable_dir(
                        subdir, "model entry"
                    ) or subdir.name.startswith("."):
                        continue
                    candidates = []
                    if _has_source_config(subdir):
                        candidates.append((subdir, subdir.name, None))
                    else:
                        # HF Hub cache entry: models--Org--Name/snapshots/<hash>/
                        hf_resolved = _resolve_hf_cache_entry(subdir)
                        if hf_resolved is not None:
                            candidates.append(
                                (
                                    hf_resolved.snapshot_path,
                                    hf_resolved.model_id,
                                    hf_resolved.source_repo_id,
                                )
                            )
                        else:
                            for child in _iter_readable_entries(subdir, "model group"):
                                if child.name.startswith("."):
                                    continue
                                if _is_readable_dir(
                                    child, "model group entry"
                                ) and _has_source_config(child):
                                    candidates.append((child, child.name, None))

                    for path, display_name, source_repo_id in candidates:
                        if display_name in seen:
                            continue
                        seen.add(display_name)
                        try:
                            config = source_config(path)
                            size = _safetensors_size(path)
                            if size == 0:
                                continue
                            # Skip models without model_type — MLX needs it to
                            # resolve the model class, so quantizing them would
                            # produce an unloadable checkpoint.
                            mt = config.get("model_type", "") or config.get(
                                "text_config", {}
                            ).get("model_type", "")
                            if not mt:
                                continue
                            tc = config.get("text_config", {})
                            is_v41 = config.get("model_type") == "deepseek_v41"
                            has_mtp = _has_mtp_heads(
                                config
                            ) and _checkpoint_has_mtp_weights(path)
                            info = {
                                "name": display_name,
                                "path": str(path),
                                "source_repo_id": source_repo_id,
                                "size": size,
                                "size_formatted": _format_size(size),
                                "model_type": config.get("model_type", "")
                                or tc.get("model_type", ""),
                                "is_quantized": "quantization" in config
                                or "omlx_deepseek_v41" in config,
                                # Treat vision_config / vit_config / mm_vision_tower as VLM
                                # evidence (Molmo / Molmo2 use vit_config; FastVLM uses
                                # mm_vision_tower). Same predicate as model_discovery.
                                "is_vlm": _has_vision_subconfig(config),
                                "has_mtp_heads": has_mtp,
                                "has_bundled_dspark": bundled_inkling2_dspark_path(path)
                                is not None,
                                "oqh_supported": oqh_targets.supports(config),
                                "oqh_max_level": getattr(
                                    oqh_targets.scheme_for(config), "max_level", None
                                ),
                                "hidden_size": tc.get("hidden_size")
                                or config.get("hidden_size")
                                or (tc.get("dim") if is_v41 else 0)
                                or 0,
                            }
                            all_models.append(info)
                            if validate_quantizable(config):
                                info_full = dict(info)
                                info_full["num_layers"] = config.get(
                                    "num_hidden_layers", 0
                                ) or tc.get("num_hidden_layers", 0)
                                info_full["num_experts"] = config.get(
                                    "num_local_experts", 0
                                )
                                if is_v41:
                                    info_full["num_layers"] = (
                                        info_full["num_layers"] or tc.get("n_layers", 0)
                                    )
                                    info_full["num_experts"] = tc.get("n_routed_experts", 0)
                                info_full["memory_streaming"] = estimate_memory(size)
                                source_models.append(info_full)
                        except Exception:
                            continue
            return source_models, all_models

        return await asyncio.to_thread(_scan)

    async def start_quantization(
        self,
        model_path: str,
        oq_level: float,
        group_size: int = 64,
        sensitivity_model_path: str = "",
        text_only: bool = False,
        dtype: str = "bfloat16",
        preserve_mtp: bool = False,
        auto_proxy_sensitivity: bool = True,
        enhanced: bool = False,
        imatrix_cache_path: str = "",
        imatrix_reuse_cache: bool = True,
        imatrix_strict: bool = False,
        imatrix_num_samples: int = 128,
        imatrix_seq_length: int = 512,
        mtp_assistant_model_path: str = "",
        preserve_ngram_table: bool = False,
        hadamard: bool = False,
        search_helpers: tuple[str, ...] = (),
        trust_remote_code: bool = False,
        durable_checkpoint: bool = False,
    ) -> QuantTask:
        """Start a quantization job.

        Args:
            model_path: Path to source model directory.
            oq_level: oQ level from OQ_LEVELS.
            dtype: Target fp dtype for non-quantized weights and quant
                scales/biases. "bfloat16" (default) or "float16".
            mtp_assistant_model_path: Optional checkpoint whose MTP head is
                merged into the output. A Gemma 4 assistant donor uses the
                assistant merge; any other donor grafts its native
                Qwen3.5/3.6 mtp.* head (same-geometry, same-tokenizer
                pairs only). Validated at submission.
            preserve_ngram_table: Keep DeepSeek V4.1 Engram tables in their
                original FP8 storage, or a Qwen4 checkpoint's n-gram PLE
                table at checkpoint precision, instead of quantizing them.
            search_helpers: Node ids of paired CUDA helpers that share the oQh
                trellis search.

        Returns:
            The created QuantTask.

        Raises:
            ValueError: On invalid inputs or output conflict.
        """
        from ..oq import (
            GEMMA4_ASSISTANT_TYPES,
            OQ_DTYPES,
            OQ_LEVELS,
            _validate_oq_dtype_for_model,
            _validate_v41_oq_settings,
            keeps_bundled_draft,
            resolve_output_name,
            validate_gemma4_assistant_pair,
            validate_mtp_donor_pair,
        )
        from ..utils.model_loading import _checkpoint_has_mtp_weights

        if oq_level not in OQ_LEVELS:
            raise ValueError(
                f"Invalid oQ level {oq_level}. Must be one of {sorted(OQ_LEVELS)}"
            )
        if dtype not in OQ_DTYPES:
            raise ValueError(f"Invalid dtype {dtype!r}. Must be one of {OQ_DTYPES}")

        source = Path(model_path)
        if not _has_source_config(source):
            raise ValueError(f"Model not found: {model_path}")

        config = source_config(source)
        if durable_checkpoint and (
            not hadamard or config.get("model_type") in ("deepseek_v41", "ernie5_5_moe")
        ):
            raise ValueError("Durable checkpoints require the resumable oQh pipeline")
        if config.get("model_type") == "deepseek_v41":
            _validate_v41_oq_settings(oq_level, dtype, group_size)
        elif preserve_ngram_table and not is_qwen4_exp_model_type(
            config.get("model_type")
        ):
            raise ValueError(
                "Keeping the original Engram tables is only available for "
                "DeepSeek V4.1 and Qwen4 models"
            )
        _validate_oq_dtype_for_model(config, dtype)

        source_size = _safetensors_size(source)
        if source_size == 0:
            raise ValueError(f"No .safetensors files found in {model_path}")

        model_name, output_base_name = _source_model_names(source)

        if preserve_mtp and not _checkpoint_has_mtp_weights(source):
            logger.warning(
                "Preserve MTP requested for %s, but no mtp.* tensors were "
                "found in the checkpoint; disabling MTP preservation",
                model_name,
            )
            preserve_mtp = False

        if preserve_mtp and mtp_assistant_model_path:
            raise ValueError(
                "Choose either 'Preserve MTP weights' or 'Combine MTP head', "
                "not both"
            )
        if mtp_assistant_model_path:
            assistant = Path(mtp_assistant_model_path)
            if not assistant.exists() or not (assistant / "config.json").exists():
                raise ValueError(
                    f"Assistant model not found: {mtp_assistant_model_path}"
                )
            with open(assistant / "config.json") as f:
                assistant_config = json.load(f)
            if assistant_config.get("model_type") in GEMMA4_ASSISTANT_TYPES.values():
                validate_gemma4_assistant_pair(config, assistant_config)
            else:
                validate_mtp_donor_pair(source, assistant)
                if _checkpoint_has_mtp_weights(source):
                    logger.warning(
                        "Recipient %s ships its own MTP head; it will be "
                        "stripped and replaced by the donor head from %s",
                        model_name,
                        assistant.name,
                    )

        # oQh builds on the oQe calibration.
        enhanced = enhanced or hadamard
        output_name = resolve_output_name(
            output_base_name,
            oq_level,
            dtype,
            preserve_mtp=preserve_mtp
            or keeps_bundled_draft(source, text_only=text_only),
            enhanced=enhanced,
            preserve_ngram_table=preserve_ngram_table,
            hadamard=hadamard,
        )
        if mtp_assistant_model_path and not output_name.endswith("-mtp"):
            output_name += "-mtp"
        output_path = self._output_dir / output_name

        if output_path.exists() and not (
            hadamard
            and not durable_checkpoint
            and not (output_path / _OQH_BUILD_KEY).exists()
            and oqh_format.is_unfinished_build(output_path)
        ):
            raise ValueError(
                f"Output directory already exists: {output_path}. "
                "Delete it first via the Manager tab."
            )

        # Check for duplicate active tasks (same level + dtype combo)
        for task in self._tasks.values():
            if (
                task.model_path == model_path
                and task.oq_level == oq_level
                and task.dtype == dtype
                and task.enhanced == enhanced
                and task.hadamard == hadamard
                and task.preserve_ngram_table == preserve_ngram_table
                and task.status in _ACTIVE_STATUSES
            ):
                raise ValueError(
                    f"Quantization for '{model_name}' at oQ{oq_level:g}"
                    f"{'h' if hadamard else ('e' if enhanced else '')} "
                    f"({dtype}) is already in progress"
                )
            # A failed job removes its output directory.
            if task.output_path == str(output_path) and (
                task.status in _ACTIVE_STATUSES or task.status == QuantStatus.PAUSED
            ):
                raise ValueError(f"Another quantization is writing to {output_path}")

        if enhanced:
            if imatrix_num_samples < 1:
                raise ValueError("imatrix_num_samples must be >= 1")
            if imatrix_seq_length < 1:
                raise ValueError("imatrix_seq_length must be >= 1")
            if not imatrix_cache_path:
                digest = hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:12]
                imatrix_cache_path = str(
                    self._output_dir
                    / ".oqe_imatrix"
                    / (
                        f"{output_base_name}-{digest}-s{int(imatrix_num_samples)}"
                        f"-l{int(imatrix_seq_length)}.npz"
                    )
                )

        task_id = str(uuid.uuid4())
        task = QuantTask(
            task_id=task_id,
            model_name=model_name,
            model_path=model_path,
            oq_level=oq_level,
            output_name=output_name,
            output_path=str(output_path),
            source_size=source_size,
            group_size=group_size,
            sensitivity_model_path=sensitivity_model_path,
            text_only=text_only,
            dtype=dtype,
            preserve_mtp=preserve_mtp,
            auto_proxy_sensitivity=auto_proxy_sensitivity,
            enhanced=enhanced,
            imatrix_cache_path=imatrix_cache_path,
            imatrix_reuse_cache=imatrix_reuse_cache,
            imatrix_strict=imatrix_strict,
            imatrix_num_samples=imatrix_num_samples,
            imatrix_seq_length=imatrix_seq_length,
            mtp_assistant_model_path=mtp_assistant_model_path,
            preserve_ngram_table=preserve_ngram_table,
            hadamard=hadamard,
            durable_checkpoint=durable_checkpoint,
            search_helpers=search_helpers,
            trust_remote_code=trust_remote_code,
        )
        if durable_checkpoint:
            directory = self._job_dir(task)
            directory.mkdir(mode=0o700, parents=True, exist_ok=False)
            pending = directory / "task.tmp"
            with pending.open("x") as stream:
                record = asdict(task)
                # Live provenance only. Keep the restart record compatible with older builds.
                record.pop("pause_reason")
                json.dump(record, stream)
                stream.flush()
                os.fsync(stream.fileno())
                fcntl.flock(stream, fcntl.LOCK_EX)
                # Keep the same inode locked across publication and worker startup.
                self._job_locks[task_id] = os.fdopen(os.dup(stream.fileno()))
                pending.replace(directory / "task.json")
        self._tasks[task_id] = task

        self._active_tasks[task_id] = asyncio.create_task(
            self._run_quantization(task_id)
        )

        logger.info(
            f"oQ quantization queued: {model_name} -> "
            f"oQ{oq_level:g}{task.variant} "
            f"(task_id={task_id})"
        )
        return task

    async def pause_quantization(self, task_id: str, *, reason: str = "manual") -> bool:
        task = self._tasks.get(task_id)
        if (
            not task
            or not task.durable_checkpoint
            or task.status not in _ACTIVE_STATUSES
            or task.status == QuantStatus.SAVING
            or task_id in self._cancelled
        ):
            return False
        if task_id not in self._pausing:
            task.pause_reason = reason
        self._pausing.add(task_id)
        task.status = QuantStatus.PAUSING
        task.phase = "Waiting for a quantizer progress boundary"
        return True

    async def resume_quantization(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        if (
            not task
            or task.status != QuantStatus.PAUSED
            or task_id in self._active_tasks
        ):
            return False
        if Path(task.output_path).exists():
            raise ValueError("Output already exists; refusing to overwrite it")
        if not self._claim_job(task):
            return False
        task.status = QuantStatus.PENDING
        task.error = ""
        task.pause_reason = ""
        task.phase = task.progress_detail = ""
        task.progress_meta = {}
        task.progress = task.completed_at = task.started_at = 0.0
        self._active_tasks[task_id] = asyncio.create_task(
            self._run_quantization(task_id)
        )
        return True

    async def cancel_quantization(self, task_id: str) -> bool:
        """Cancel an active quantization task."""
        task = self._tasks.get(task_id)
        if task is None:
            return False
        if task.durable_checkpoint:
            if (
                task.status not in _ACTIVE_STATUSES
                and task.status != QuantStatus.PAUSED
            ):
                return False
            if task_id in self._cancelled:
                return False
            worker = self._active_tasks.get(task_id)
            if not worker and not self._claim_job(task):
                return False
            self._cancelled.add(task_id)
            if worker:
                await asyncio.shield(worker)
            else:
                try:
                    shutil.rmtree(self._job_dir(task))
                    task.status = QuantStatus.CANCELLED
                finally:
                    self._job_locks.pop(task_id).close()
            return True
        if task.status not in _ACTIVE_STATUSES:
            return False

        self._cancelled.add(task_id)
        task.status = QuantStatus.CANCELLED

        progress_task = self._progress_tasks.pop(task_id, None)
        if progress_task and not progress_task.done():
            progress_task.cancel()

        active_task = self._active_tasks.get(task_id)
        # Never clear GPU buffers or remove output under a live worker.
        if active_task and not active_task.done():
            await asyncio.shield(active_task)
        elif Path(task.output_path).exists():
            shutil.rmtree(task.output_path, ignore_errors=True)

        logger.info(f"oQ quantization cancelled: {task.model_name} (task_id={task_id})")
        return True

    def remove_task(self, task_id: str) -> bool:
        """Remove a completed/failed/cancelled task from the list."""
        task = self._tasks.get(task_id)
        if task is None:
            return False
        if task.status in _ACTIVE_STATUSES or task.status == QuantStatus.PAUSED:
            return False
        del self._tasks[task_id]
        self._cancelled.discard(task_id)
        return True

    def get_tasks(self) -> list[dict]:
        """Return all tasks as serializable dicts."""
        return [t.to_dict() for t in self._tasks.values()]

    @property
    def is_quantizing(self) -> bool:
        """Check if any quantization task is actively running."""
        return self._owner is not None or any(t.status in _ACTIVE_STATUSES for t in self._tasks.values())

    async def shutdown(self) -> None:
        """Pause checkpointed jobs and cancel other active tasks."""
        for task_id in list(self._active_tasks):
            if task_id not in self._active_tasks:
                continue
            if self._tasks[task_id].durable_checkpoint:
                worker = self._active_tasks[task_id]
                await self.pause_quantization(task_id, reason="shutdown")
                await asyncio.shield(worker)
            else:
                await self.cancel_quantization(task_id)

    async def wait_for_metal(self):
        # Idle cache reclaim can wake a scheduler even with no HTTP lease.
        while not self._metal_open.is_set():
            self._maintenance.set()
            await self._metal_open.wait()

    def _open_metal(self):
        self._maintenance.clear()
        self._metal_open.set()

    @asynccontextmanager
    async def _exclusive_job(self, task):
        async with self._quant_sem:
            self._owner = task
            if self.engine_pool is not None:
                self.engine_pool.quantization_exclusive = self
            try:
                yield
            finally:
                if self.engine_pool is not None:
                    self.engine_pool.quantization_exclusive = None
                self._open_metal()
                self._owner = None
                for waiter in self._waiting:
                    if not waiter.done():
                        waiter.set_result(False)
                self._waiting.clear()
                self._demand.clear()

    def scheduling(self):
        if self._chats:
            state = "remote_chat" if self._remote else "chat"
            if self._mode == "quant_first":
                state = "draining"
        elif self._draining:
            state = "draining"
        elif self._remote:
            state = "remote_search"
        else:
            state = "quantizing" if self.is_quantizing else "idle"
        return {"mode": self._mode, "state": state}

    def set_scheduling(self, mode):
        if mode not in ("chat_first", "parallel", "quant_first"):
            raise ValueError("Invalid oQ scheduling mode")
        if self._scheduling_file is not None:
            from tempfile import NamedTemporaryFile
            target = self._scheduling_file
            with NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    json.dump(mode, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
        self._mode = mode
        if mode == "parallel":
            self._parallel.set()
            if self._remote:
                self._grant_waiters()
        else:
            self._parallel.clear()
        if mode == "quant_first":
            # Granted tickets count as current chats, even before headers.
            for ready in self._waiting:
                if not ready.done():
                    ready.set_result(False)
            self._demand.clear()
        return self.scheduling()

    async def enter_chat(self, request):
        # All state except the cheap worker-side demand hint belongs to the
        # event loop. Reserve before waking; cancellation can win that race.
        owner = self._owner
        if (self._mode == "quant_first" or not owner or not owner.durable_checkpoint or
                owner.status not in (QuantStatus.LOADING, QuantStatus.QUANTIZING)):
            return False
        ready = asyncio.get_running_loop().create_future()
        self._waiting.add(ready)
        if self._remote and self._mode == "parallel":
            self._grant_waiters()
        else:
            self._demand.set()
        admitted = False
        try:
            async with asyncio.timeout(60):
                while True:
                    if not ready.done():
                        await asyncio.wait({ready}, timeout=.05)
                    if await request.is_disconnected():
                        return False
                    if ready.done():
                        break
                admitted = ready.result()
                return admitted
        except TimeoutError:
            return False
        finally:
            if not ready.done():
                ready.cancel()
            elif ready.result() and not admitted:
                self.leave_chat()
            self._waiting.discard(ready)
            if not self._waiting:
                self._demand.clear()

    def leave_chat(self):
        self._chats -= 1
        if not self._chats:
            self._idle.set()

    def _grant_waiters(self):
        self._demand.clear()
        for ready in self._waiting:
            if not ready.done():
                self._idle.clear()
                self._chats += 1
                ready.set_result(True)

    async def _drain_chats(self):
        self._draining = True
        try:
            await self._idle.wait()
            if self.engine_pool is not None:
                await self.engine_pool.drain_for_quantization(self)
        finally:
            self._draining = False

    async def _serve_batch(self):
        # Snapshot one cohort; later arrivals wait for the next boundary.
        self._open_metal()
        self._grant_waiters()
        await self._drain_chats()

    async def _begin_remote(self):
        if self._mode != "parallel" or self.engine_pool is None:
            return False
        self._remote = True
        self._open_metal()
        self._grant_waiters()
        return True

    async def _end_remote(self):
        # Stop admissions before the first await, including on helper errors.
        self._remote = False
        await self._drain_chats()

    @contextmanager
    def _remote_window(self, loop):
        # Only the quantizer thread synchronizes its own MLX stream. The
        # event loop owns admissions and fences every resident executor.
        if not self._parallel.is_set():
            yield False
            return
        mx.synchronize()
        opened = asyncio.run_coroutine_threadsafe(self._begin_remote(), loop).result()
        try:
            yield opened
        finally:
            if opened:
                asyncio.run_coroutine_threadsafe(self._end_remote(), loop).result()

    async def _run_quantization(self, task_id: str) -> None:
        """Execute the quantization pipeline in background."""
        task = self._tasks[task_id]
        try:
            async with self._exclusive_job(task):
                loop = asyncio.get_running_loop()
                if task_id in self._cancelled:
                    return

                if task_id in self._pausing:
                    raise _QuantPaused
                if self.engine_pool is not None:
                    task.status = QuantStatus.LOADING
                    await self._drain_chats()
                    if task_id in self._cancelled:
                        raise _QuantCancelled(task_id)
                    if task_id in self._pausing:
                        raise _QuantPaused
                # Ensure GPU is clean before starting (previous task may have been cancelled)
                # Metal command buffers need full sync + cache clear after cancellation
                if HAS_MLX:
                    for _ in range(3):
                        try:
                            mx.synchronize()
                            mx.clear_cache()
                            break
                        except Exception:
                            await asyncio.sleep(1.0)

                # Phase 1: Loading
                task.status = QuantStatus.LOADING
                task.started_at = time.time()
                task.phase = "Loading model..."
                task.progress = 5.0

                def _progress_cb(
                    phase: str,
                    pct: float,
                    detail: str = "",
                    meta: dict | None = None,
                ) -> None:
                    if task_id in self._cancelled:
                        raise _QuantCancelled(f"Task {task_id} cancelled")
                    if task_id in self._pausing and phase != "saving":
                        raise _QuantPaused
                    # Durable oqh| progress is emitted only after the journal
                    # commits a batch (or validates a replay). Never park in
                    # calibration, helper dispatch, or the saving phase.
                    if (task.durable_checkpoint and phase.startswith("oqh|")
                            and (self._demand.is_set() or self._maintenance.is_set())):
                        if HAS_MLX:
                            mx.synchronize()
                        asyncio.run_coroutine_threadsafe(self._serve_batch(), loop).result()
                        if task_id in self._cancelled:
                            raise _QuantCancelled(task_id)
                        if task_id in self._pausing:
                            raise _QuantPaused
                    base_phase = phase.split("|", 1)[0]
                    if base_phase.startswith("quantizing") or base_phase in ("refine", "oqh"):
                        task.status = QuantStatus.QUANTIZING
                    elif base_phase == "saving":
                        task.status = QuantStatus.SAVING
                    else:
                        task.status = QuantStatus.LOADING
                    task.phase = self._phase_label(phase, task.oq_level, task.variant)
                    task.progress_detail = detail or ""
                    task.progress_meta = meta or {}
                    task.progress = pct
                    task._last_progress_callback_at = time.time()

                # Start time-based progress estimation
                self._progress_tasks[task_id] = asyncio.create_task(
                    self._estimate_progress(task_id)
                )

                from ..oq import quantize_oq_streaming

                output = (
                    self._job_dir(task) / task.output_name
                    if task.durable_checkpoint
                    else Path(task.output_path)
                )
                async def run_worker(fn, *args, **kwargs):
                    def fenced_call():
                        try:
                            if not task.durable_checkpoint or not task.search_helpers:
                                return fn(*args, **kwargs)
                            from ..oqh.remote_search import remote_window

                            token = remote_window.set(functools.partial(self._remote_window, loop))
                            try:
                                return fn(*args, **kwargs)
                            finally:
                                remote_window.reset(token)
                        finally:
                            if HAS_MLX:
                                mx.synchronize()

                    call = functools.partial(contextvars.copy_context().run, fenced_call)
                    future = asyncio.get_running_loop().run_in_executor(None, call)
                    # An asyncio cancellation must not release the job lock while
                    # the executor thread can still write to the checkpoint.
                    while not future.done():
                        try:
                            await asyncio.shield(future)
                        except asyncio.CancelledError:
                            if task.durable_checkpoint:
                                await self.pause_quantization(task_id, reason="shutdown")
                            else:
                                self._cancelled.add(task_id)
                                task.status = QuantStatus.CANCELLED
                    return future.result()

                await run_worker(
                    quantize_oq_streaming,
                    task.model_path,
                    str(output),
                    task.oq_level,
                    task.group_size,
                    _progress_cb,
                    task.text_only,
                    None,  # target_bpw
                    None,  # hard_cap_bpw
                    task.sensitivity_model_path,
                    task.dtype,
                    task.preserve_mtp,
                    task.auto_proxy_sensitivity,
                    trust_remote_code=task.trust_remote_code,
                    enhanced=task.enhanced,
                    imatrix_cache_path=task.imatrix_cache_path,
                    imatrix_reuse_cache=task.imatrix_reuse_cache,
                    imatrix_strict=task.imatrix_strict,
                    imatrix_num_samples=task.imatrix_num_samples,
                    imatrix_seq_length=task.imatrix_seq_length,
                    preserve_ngram_table=task.preserve_ngram_table,
                    hadamard=task.hadamard,
                    search_helpers=task.search_helpers,
                    **({"durable_checkpoint": True} if task.durable_checkpoint else {}),
                )

                if task_id in self._cancelled:
                    return

                if task.mtp_assistant_model_path:
                    from ..oq import combine_mtp_into_output

                    _progress_cb("saving", 97.0, "Merging MTP head...")
                    await run_worker(
                        combine_mtp_into_output,
                        str(output),
                        task.mtp_assistant_model_path,
                    )

                if task_id in self._cancelled:
                    return

                if task.durable_checkpoint:
                    if Path(task.output_path).exists():
                        raise ValueError("Output already exists; refusing to overwrite it")
                    output.rename(task.output_path)
                    (self._job_dir(task) / "task.json").unlink()
                    self._job_dir(task).rmdir()

                # Complete
                task.status = QuantStatus.COMPLETED
                task.progress = 100.0
                task.phase = "Completed"
                task.progress_detail = ""
                task.progress_meta = {}
                task.completed_at = time.time()
                task.output_size = _dir_size(Path(task.output_path))

                elapsed = task.completed_at - task.started_at
                logger.info(
                    f"oQ quantization completed: {task.output_name} "
                    f"({elapsed:.0f}s, {_format_size(task.output_size)})"
                )

                if self._on_complete:
                    try:
                        result = self._on_complete()
                        if asyncio.iscoroutine(result):
                            await result
                    except Exception:
                        logger.exception("on_complete callback failed")

        except asyncio.CancelledError:
            if task.status not in (QuantStatus.CANCELLED, QuantStatus.FAILED):
                task.status = QuantStatus.CANCELLED
        except _QuantPaused:
            task.status = QuantStatus.PAUSED
            task.phase = "Paused"
        except _QuantCancelled:
            if task.status != QuantStatus.CANCELLED:
                task.status = QuantStatus.CANCELLED
        except Exception as e:
            if task_id not in self._cancelled:
                task.status = QuantStatus.FAILED
                task.pause_reason = ""
                task.error = str(e)
                task.completed_at = time.time()
                logger.exception(f"oQ quantization failed: {task.model_name} -> {e}")
                # Clean up partial output
                output = Path(task.output_path)
                if task.durable_checkpoint:
                    task.status = QuantStatus.PAUSED
                    task.phase = "Stopped; checkpoint retained"
                elif output.exists():
                    shutil.rmtree(output, ignore_errors=True)
        finally:
            if task_id in self._cancelled and not task.durable_checkpoint:
                shutil.rmtree(task.output_path, ignore_errors=True)
            self._pausing.discard(task_id)
            pt = self._progress_tasks.pop(task_id, None)
            if pt and not pt.done():
                pt.cancel()
            self._active_tasks.pop(task_id, None)
            lock = self._job_locks.pop(task_id, None)
            if lock:
                try:
                    if task_id in self._cancelled:
                        shutil.rmtree(self._job_dir(task))
                        task.status = QuantStatus.CANCELLED
                finally:
                    lock.close()

    async def _estimate_progress(self, task_id: str) -> None:
        """Estimate progress by time during quantize phase (30-90%)."""
        task = self._tasks.get(task_id)
        if task is None:
            return

        source_gb = max(task.source_size / (1024**3), 0.1)
        estimated_total = source_gb * 3.0
        start = time.time()

        try:
            while task_id not in self._cancelled and task.status in _ACTIVE_STATUSES:
                await asyncio.sleep(2)
                elapsed = time.time() - start
                if time.time() - getattr(task, "_last_progress_callback_at", 0.0) < 5:
                    continue
                if task.status == QuantStatus.QUANTIZING:
                    if self._has_explicit_quant_progress(task):
                        continue
                    fraction = min(elapsed / estimated_total, 0.95)
                    task.progress = max(task.progress, 30.0 + fraction * 60.0)
                elif task.status == QuantStatus.SAVING:
                    # During save, poll output dir size
                    output = Path(task.output_path)
                    if output.exists() and task.source_size > 0:
                        current = _dir_size(output)
                        # Estimate output as source * (oq_level / 16)
                        expected = task.source_size * task.oq_level / 16
                        if expected > 0:
                            save_frac = min(current / expected, 0.99)
                            task.progress = max(task.progress, 90.0 + save_frac * 10.0)
        except asyncio.CancelledError:
            pass

    @staticmethod
    def _has_explicit_quant_progress(task: QuantTask) -> bool:
        """Return True once the quantizer emits byte-level progress."""
        meta = task.progress_meta if isinstance(task.progress_meta, dict) else {}
        try:
            total_bytes = int(meta.get("total_bytes") or 0)
            processed_bytes = int(meta.get("processed_bytes") or 0)
        except (TypeError, ValueError):
            return False
        return total_bytes > 0 and processed_bytes >= 0

    @staticmethod
    def _phase_label(phase: str, oq_level: float, variant: str = "") -> str:
        """Human-readable phase label."""
        oq_label = f"oQ{oq_level:g}{variant}"
        labels = {
            "loading": "Loading model...",
            "imatrix": "Collecting oQe imatrix...",
            "quantizing": f"Quantizing to {oq_label}...",
            "refine": "Refining oQe codes...",
            "oqh": "Writing oQh tensors...",
            "saving": "Saving quantized model...",
        }
        if phase.startswith("oqh|"):
            _, pct, eta = phase.split("|")
            return f"Writing oQh tensors: {pct}% ({eta} remaining)"
        # Handle progress: "quantizing_eta|792|879|0:02"
        if phase.startswith("quantizing_eta|"):
            parts = phase.split("|")
            current = parts[1] if len(parts) > 1 else "?"
            total = parts[2] if len(parts) > 2 else "?"
            eta = parts[3] if len(parts) > 3 and parts[3] else ""
            pct = (
                int(int(current) / max(int(total), 1) * 100)
                if current.isdigit() and total.isdigit()
                else 0
            )
            label = f"{oq_label}: {pct}%"
            if eta:
                label += f" ({eta} remaining)"
            return label
        return labels.get(phase, phase)
