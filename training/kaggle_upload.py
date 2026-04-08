"""Async Kaggle dataset uploader for spot instance checkpoint persistence.

On preemptible (spot) TPU/GPU VMs, checkpoints can be lost at any time.
This module uploads checkpoints, training metrics, and XLA compilation
caches to Kaggle Datasets in a background thread so uploads never block
training compute.

Usage:
    from kaggle_upload import KaggleUploader

    uploader = KaggleUploader(dataset_slug="my-model-checkpoints")
    uploader.upload(checkpoint_dir, step=200)               # non-blocking
    uploader.upload_metrics(output_dir, step=200)           # upload logs
    uploader.upload_xla_cache(step=200)                     # upload graph cache
    uploader.upload_final(output_dir)                       # final model
    uploader.wait()                                         # call before exit

Environment variables (set in .env or shell):
    KAGGLE_USERNAME       - Kaggle account username
    KAGGLE_KEY            - Kaggle API key
    KAGGLE_UPLOAD         - Set to "1" to enable uploads (default: disabled)
    XLA_PERSISTENT_CACHE_PATH - Directory for XLA compilation cache (TPU only)
"""

import json
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time

from transformers import TrainerCallback

logger = logging.getLogger(__name__)


def setup_xla_cache(output_dir):
    """Configure XLA persistent compilation cache.

    XLA graph compilation on TPU v6e-8 can take 5-10+ minutes on first run.
    Persisting the cache avoids recompilation after spot preemption or restart.
    Must be called BEFORE any torch_xla imports to take effect.

    Args:
        output_dir: Base output directory; cache is stored in {output_dir}/xla_cache.

    Returns:
        Path to the XLA cache directory.
    """
    cache_dir = os.environ.get(
        "XLA_PERSISTENT_CACHE_PATH",
        os.path.join(output_dir, "xla_cache"),
    )
    os.makedirs(cache_dir, exist_ok=True)
    os.environ["XLA_PERSISTENT_CACHE_PATH"] = cache_dir
    return cache_dir


class KaggleUploader:
    """Non-blocking Kaggle dataset uploader using a background thread.

    Uploads are queued and processed sequentially in a daemon thread.
    Training is never blocked -- if the VM is preempted mid-upload, the
    last successfully uploaded version is still safe on Kaggle.

    Args:
        dataset_slug: Name for the Kaggle dataset (e.g. "gemma3-4b-sft-ckpts").
                      Created under KAGGLE_USERNAME automatically.
        upload_message: Version message template. {step} is replaced with
                        the checkpoint step number if available.
    """

    def __init__(self, dataset_slug, upload_message="step-{step}"):
        self.username = os.environ.get("KAGGLE_USERNAME", "")
        self.api_key = os.environ.get("KAGGLE_KEY", "")
        self.enabled = os.environ.get("KAGGLE_UPLOAD", "0") == "1"
        self.dataset_slug = dataset_slug
        self.upload_message = upload_message

        self._queue = queue.Queue()
        self._thread = None
        self._dataset_exists = {}  # track per dataset_slug

        if not self.enabled:
            logger.info("Kaggle upload disabled (KAGGLE_UPLOAD=0)")
            return

        if not self.username or not self.api_key:
            logger.warning(
                "KAGGLE_USERNAME or KAGGLE_KEY not set. Uploads disabled. "
                "Set them in .env or as environment variables."
            )
            self.enabled = False
            return

        # Set credentials for kaggle CLI (reads from env, not ~/.kaggle/)
        os.environ["KAGGLE_USERNAME"] = self.username
        os.environ["KAGGLE_KEY"] = self.api_key

        # Start background worker
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        logger.info(f"Kaggle uploader started: {self.username}/{self.dataset_slug}")

    def upload(self, checkpoint_dir, step=None, extra_files=None):
        """Queue a checkpoint directory for async upload.

        Args:
            checkpoint_dir: Path to the checkpoint directory to upload.
            step: Optional step number for the version message.
            extra_files: Optional list of extra file paths to include
                         (e.g. training_log.json, training_log.csv).
        """
        if not self.enabled:
            return

        if not os.path.isdir(checkpoint_dir):
            logger.warning(f"Checkpoint dir not found, skipping: {checkpoint_dir}")
            return

        self._queue.put({
            "type": "checkpoint",
            "dir": checkpoint_dir,
            "step": step,
            "extra_files": extra_files or [],
            "slug": self.dataset_slug,
        })
        logger.info(f"Queued checkpoint upload: {checkpoint_dir} (step={step})")

    def upload_metrics(self, output_dir, step=None):
        """Queue training metrics (JSON/CSV logs) for upload.

        Uploads training_log.json and training_log.csv from output_dir
        so metrics survive preemption even between checkpoints.

        Args:
            output_dir: Directory containing training_log.json/csv.
            step: Optional step number for the version message.
        """
        if not self.enabled:
            return

        metrics_files = []
        for fname in ("training_log.json", "training_log.csv"):
            fpath = os.path.join(output_dir, fname)
            if os.path.isfile(fpath):
                metrics_files.append(fpath)

        if not metrics_files:
            logger.warning(f"No metrics files found in {output_dir}")
            return

        slug = f"{self.dataset_slug}-metrics"
        self._queue.put({
            "type": "files",
            "files": metrics_files,
            "step": step,
            "slug": slug,
        })
        logger.info(f"Queued metrics upload: {metrics_files} (step={step})")

    def upload_xla_cache(self, step=None):
        """Queue the XLA compilation cache for upload.

        Preserves compiled TPU graphs so restarts after preemption skip
        the expensive initial compilation (can save 5-10+ minutes).

        Args:
            step: Optional step number for the version message.
        """
        if not self.enabled:
            return

        cache_dir = os.environ.get("XLA_PERSISTENT_CACHE_PATH", "")
        if not cache_dir or not os.path.isdir(cache_dir):
            logger.warning("XLA_PERSISTENT_CACHE_PATH not set or not found")
            return

        slug = f"{self.dataset_slug}-xla-cache"
        self._queue.put({
            "type": "checkpoint",
            "dir": cache_dir,
            "step": step,
            "extra_files": [],
            "slug": slug,
        })
        logger.info(f"Queued XLA cache upload: {cache_dir}")

    def upload_final(self, output_dir, step=None):
        """Queue the final model output directory for upload.

        Includes all files in output_dir (model weights, tokenizer, metrics).

        Args:
            output_dir: Final model output directory.
            step: Optional step number (defaults to 'final' in message).
        """
        if not self.enabled:
            return

        if not os.path.isdir(output_dir):
            logger.warning(f"Output dir not found, skipping: {output_dir}")
            return

        self._queue.put({
            "type": "checkpoint",
            "dir": output_dir,
            "step": step or "final",
            "extra_files": [],
            "slug": self.dataset_slug,
        })
        logger.info(f"Queued final upload: {output_dir}")

    def wait(self, timeout=600):
        """Block until all queued uploads complete. Call before process exit.

        Args:
            timeout: Max seconds to wait (default: 10 min).
        """
        if not self.enabled or self._thread is None:
            return

        self._queue.put(None)  # sentinel
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            logger.warning(f"Upload thread still alive after {timeout}s timeout")

    def _worker(self):
        """Background thread: process upload queue sequentially."""
        while True:
            item = self._queue.get()
            if item is None:
                break

            try:
                if item["type"] == "checkpoint":
                    self._do_upload_dir(
                        item["dir"], item["step"],
                        item.get("extra_files", []), item["slug"],
                    )
                elif item["type"] == "files":
                    self._do_upload_files(
                        item["files"], item["step"], item["slug"],
                    )
            except Exception as e:
                logger.error(f"Upload failed: {e}")
            finally:
                self._queue.task_done()

    def _do_upload_dir(self, source_dir, step, extra_files, slug):
        """Upload a directory (checkpoint, cache, or final model) to Kaggle."""
        start = time.time()
        step_str = str(step) if step is not None else "latest"
        msg = self.upload_message.format(step=step_str)

        staging_dir = tempfile.mkdtemp(prefix="kaggle_upload_")
        try:
            # Copy source directory contents to staging
            for item in os.listdir(source_dir):
                src = os.path.join(source_dir, item)
                dst = os.path.join(staging_dir, item)
                if os.path.isdir(src):
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)

            # Copy extra files (e.g. metrics)
            for fpath in extra_files:
                if os.path.isfile(fpath):
                    shutil.copy2(fpath, os.path.join(staging_dir, os.path.basename(fpath)))

            self._kaggle_push(staging_dir, slug, msg)
            elapsed = time.time() - start
            logger.info(f"Uploaded {slug} v='{msg}' ({elapsed:.0f}s)")

        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    def _do_upload_files(self, file_paths, step, slug):
        """Upload individual files (metrics) to Kaggle."""
        start = time.time()
        step_str = str(step) if step is not None else "latest"
        msg = f"metrics-{step_str}"

        staging_dir = tempfile.mkdtemp(prefix="kaggle_upload_")
        try:
            for fpath in file_paths:
                if os.path.isfile(fpath):
                    shutil.copy2(fpath, os.path.join(staging_dir, os.path.basename(fpath)))

            self._kaggle_push(staging_dir, slug, msg)
            elapsed = time.time() - start
            logger.info(f"Uploaded metrics to {slug} ({elapsed:.0f}s)")

        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    def _kaggle_push(self, staging_dir, slug, msg):
        """Create or version a Kaggle dataset from a staging directory."""
        dataset_id = f"{self.username}/{slug}"

        # Write dataset-metadata.json
        metadata = {
            "id": dataset_id,
            "title": slug,
            "licenses": [{"name": "other"}],
        }
        with open(os.path.join(staging_dir, "dataset-metadata.json"), "w") as f:
            json.dump(metadata, f)

        if slug not in self._dataset_exists:
            # Try creating; if it already exists, fall through to version
            result = subprocess.run(
                ["kaggle", "datasets", "create", "-p", staging_dir, "-q"],
                capture_output=True, text=True, timeout=300,
            )
            combined = (result.stdout or "") + (result.stderr or "")
            if result.returncode == 0:
                self._dataset_exists[slug] = True
                return  # First create already uploads the data
            elif "already exists" in combined.lower():
                self._dataset_exists[slug] = True
            else:
                logger.error(f"Dataset create failed for {slug}: {combined}")
                return

        # Upload new version
        result = subprocess.run(
            [
                "kaggle", "datasets", "version",
                "-p", staging_dir,
                "-m", msg,
                "-q",
                "--dir-mode", "zip",
            ],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            logger.error(f"Version upload failed for {slug}: {result.stderr or result.stdout}")


class KaggleUploadCallback(TrainerCallback):
    """HuggingFace TrainerCallback that uploads checkpoints + metrics to Kaggle.

    Drop-in callback for TRL SFTTrainer / DPOTrainer. Uploads happen in a
    background thread and never block training.

    Usage:
        from kaggle_upload import KaggleUploadCallback
        trainer = SFTTrainer(..., callbacks=[KaggleUploadCallback("gemma3-sft")])

    Requires: KAGGLE_UPLOAD=1 in environment to activate.
    """

    def __init__(self, dataset_slug):
        self.uploader = KaggleUploader(dataset_slug=dataset_slug)

    def on_save(self, args, state, control, **kwargs):
        """Called after Trainer saves a checkpoint."""
        if not self.uploader.enabled:
            return
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if os.path.isdir(ckpt_dir):
            metrics_files = [
                os.path.join(args.output_dir, f)
                for f in ("training_log.json", "training_log.csv")
                if os.path.isfile(os.path.join(args.output_dir, f))
            ]
            self.uploader.upload(ckpt_dir, step=state.global_step, extra_files=metrics_files)
            self.uploader.upload_metrics(args.output_dir, step=state.global_step)

    def on_train_end(self, args, state, control, **kwargs):
        """Called after training completes. Uploads final model + waits."""
        if not self.uploader.enabled:
            return
        self.uploader.upload_final(args.output_dir)
        self.uploader.upload_metrics(args.output_dir, step="final")
        logger.info("Waiting for Kaggle uploads to finish...")
        self.uploader.wait()
        logger.info("Kaggle uploads complete.")
