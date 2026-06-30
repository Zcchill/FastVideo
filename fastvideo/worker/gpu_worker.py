# SPDX-License-Identifier: Apache-2.0
import os
from typing import Any, cast

import torch

from fastvideo.distributed import (cleanup_dist_env_and_memory, maybe_init_distributed_environment_and_model_parallel)
from fastvideo.distributed.parallel_state import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines import ForwardBatch, LoRAPipeline, build_pipeline

logger = init_logger(__name__)


class Worker:

    def __init__(self, fastvideo_args: FastVideoArgs, local_rank: int, rank: int, distributed_init_method: str):
        self.fastvideo_args = fastvideo_args
        self.local_rank = local_rank
        self.rank = rank
        self.distributed_init_method = distributed_init_method

        # Init request dispatcher
        # TODO(will): add request dispatcher: use TypeBasedDispatcher from
        # utils.py
        # self._request_dispatcher = TypeBasedDispatcher(
        #     [
        # (RpcReqInput, self.handle_rpc_request),
        # (GenerateRequest, self.handle_generate_request),
        # (ExpertDistributionReq, self.expert_distribution_handle),
        #     ]
        # )

    def init_device(self) -> None:
        """Initialize the device for the worker."""

        # torch.distributed.all_reduce does not free the input tensor until
        # the synchronization point. This causes the memory usage to grow
        # as the number of all_reduce calls increases. This env var disables
        # this behavior.
        # Related issue:
        # https://discuss.pytorch.org/t/cuda-allocation-lifetime-for-inputs-to-distributed-all-reduce/191573
        os.environ["TORCH_NCCL_AVOID_RECORD_STREAMS"] = "1"
        # This env var set by Ray causes exceptions with graph building.
        os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)

        # Set environment variables BEFORE calling get_local_torch_device()
        # so that each worker uses the correct device
        if self.fastvideo_args.distributed_executor_backend == "mp":
            os.environ["LOCAL_RANK"] = str(self.local_rank)
        os.environ["RANK"] = str(self.rank)
        os.environ["WORLD_SIZE"] = str(self.fastvideo_args.num_gpus)

        # Platform-agnostic device initialization
        self.device = get_local_torch_device()

        from fastvideo.platforms import current_platform

        # Set the CUDA device BEFORE any CUDA calls
        if current_platform.is_cuda_alike():
            torch.cuda.set_device(self.device)
            self.init_gpu_memory = torch.cuda.mem_get_info(self.device)[0]
        else:
            # For MPS, we can't get memory info the same way
            self.init_gpu_memory = 0

        # Initialize the distributed environment.
        maybe_init_distributed_environment_and_model_parallel(self.fastvideo_args.tp_size, self.fastvideo_args.sp_size,
                                                              self.distributed_init_method)

        self.pipeline = build_pipeline(self.fastvideo_args)

    def execute_forward(self, forward_batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        output_batch = self.pipeline.forward(forward_batch, self.fastvideo_args)
        return cast(ForwardBatch, output_batch)

    def update_transformer_weights(self, state_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Hot-swap the transformer's parameters in place for RL weight sync.

        2026-04-24: Added for diffusionrl full-parameter FSDP weight sync.
        The previous path fell through to ``set_lora_adapter`` which (a)
        raised ``Target name ... already exists`` on the 2nd sync and
        (b) silently no-op'd on full-param state_dicts because its key
        lookup expects ``.lora_A``/``.lora_B`` suffixes. This method loads
        the full state_dict directly into the transformer module.

        2026-04-24 (bug 2): Training side emits HF Diffusers keys
        (``WanTransformer3DModel`` schema); rollout side runs FastVideo
        native Wan transformer with a renamed keyset
        (``patch_embedding.proj.*``, ``condition_embedder.time_embedder.mlp.fc_in/out.*``,
        ``blocks.N.to_q/k/v/out.*`` stripped of ``attn1.``, etc.).
        Without translation, 552/825 keys miss and 552/825 are unexpected
        → ~67% of the update is silently dropped, which is the root cause
        of flat reward. We reuse FastVideo's canonical
        ``hf_to_custom_state_dict`` + ``WanVideoArchConfig.param_names_mapping``
        so the rename stays in lockstep with the model's ``from_pretrained``
        path.
        """
        transformer = self.pipeline.modules.get("transformer")
        if transformer is None:
            return {"status": "failed: no transformer module", "loaded": 0, "missing": [], "unexpected": []}

        device = next((p.device for p in transformer.parameters()), self.device)
        target_dtype = next((p.dtype for p in transformer.parameters()), None)

        # Step 1: strip common PEFT / FSDP / HF wrapper prefixes and move
        # tensors to the target dtype/device. The resulting keys are in
        # the raw HF Diffusers Wan schema.
        stripped: dict[str, torch.Tensor] = {}
        for name, tensor in state_dict.items():
            if name.startswith("base_model.model."):
                name = name[len("base_model.model."):]
            if name.startswith("module."):
                name = name[len("module."):]
            if name.startswith("transformer."):
                name = name[len("transformer."):]
            if not torch.is_tensor(tensor):
                continue
            if target_dtype is not None and tensor.dtype != target_dtype:
                tensor = tensor.to(target_dtype)
            stripped[name] = tensor.to(device, non_blocking=True)

        # Step 2: apply the Diffusers -> FastVideo regex rename using the
        # transformer module's own ``param_names_mapping`` (dict) via the
        # canonical loader helpers. This is the same path that
        # ``fsdp_load.load_fsdp_model_from_full_state_dict`` and
        # ``LoRAPipeline.set_lora_adapter`` use, so the rename is guaranteed
        # to stay aligned with the model's ``from_pretrained`` expectations.
        try:
            from fastvideo.models.loader.utils import (
                get_param_names_mapping,
                hf_to_custom_state_dict,
            )
            mapping_dict = getattr(transformer, "param_names_mapping", None)
            if mapping_dict:
                mapping_fn = get_param_names_mapping(mapping_dict)
                mapped, _ = hf_to_custom_state_dict(stripped, mapping_fn)
            else:
                mapped = stripped
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning(
                "Worker %d update_transformer_weights rename failed (%s); "
                "falling back to prefix-strip only", self.rank, exc,
            )
            mapped = stripped

        missing, unexpected = transformer.load_state_dict(mapped, strict=False, assign=False)
        logger.info(
            "Worker %d update_transformer_weights: loaded=%d missing=%d unexpected=%d",
            self.rank, len(mapped), len(missing), len(unexpected),
            local_main_process_only=False,
        )
        # NOTE 2026-04-24: stdlib ``Logger.warning`` doesn't accept
        # ``local_main_process_only`` (only the patched ``info`` does — see
        # fastvideo/logger.py ``init_logger``). Passing that kwarg raises
        # ``TypeError`` and kills the worker mid-update, masking the real
        # keyset-mismatch diagnostic with a multiproc EOFError in the
        # training log. Plain ``logger.warning`` is fine: each rank's
        # warning carries the rank number in the message.
        if missing:
            logger.warning(
                "Worker %d update_transformer_weights missing keys (first 10): %s",
                self.rank, list(missing)[:10],
            )
        if unexpected:
            logger.warning(
                "Worker %d update_transformer_weights unexpected keys (first 10): %s",
                self.rank, list(unexpected)[:10],
            )
        return {
            "status": "transformer_weights_updated",
            "loaded": len(mapped),
            "missing": list(missing),
            "unexpected": list(unexpected),
        }

    def shutdown(self) -> dict[str, Any]:
        """Gracefully shut down the worker process"""
        logger.info("Worker %d shutting down...", self.rank, local_main_process_only=False)
        # Clean up resources
        if hasattr(self, 'pipeline') and self.pipeline is not None:
            # Clean up pipeline resources if needed
            pass

        # Destroy the distributed environment
        cleanup_dist_env_and_memory(shutdown_ray=False)

        logger.info("Worker %d shutdown complete", self.rank, local_main_process_only=False)
        return {"status": "shutdown_complete"}

    def set_lora_adapter(self, lora_nickname: str, lora_path: str | None = None) -> dict[str, Any]:
        if isinstance(self.pipeline, LoRAPipeline):
            self.pipeline.set_lora_adapter(lora_nickname, lora_path)
            logger.info("Worker %d set LoRA adapter %s with path %s", self.rank, lora_nickname, lora_path)
            return {"status": "lora_adapter_set"}
        return {"status": "failed: pipeline is not a LoRAPipeline"}

    def unmerge_lora_weights(self) -> dict[str, Any]:
        if isinstance(self.pipeline, LoRAPipeline):
            self.pipeline.unmerge_lora_weights()
            return {"status": "lora_adapter_unmerged"}
        return {"status": "failed: pipeline is not a LoRAPipeline"}

    def execute_streaming_reset(self, forward_batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> dict[str, Any]:
        self.pipeline.streaming_reset(forward_batch, self.fastvideo_args)
        return {"status": "reset_complete"}

    def execute_streaming_step(self, keyboard_action: torch.Tensor, mouse_action: torch.Tensor) -> ForwardBatch:
        return self.pipeline.streaming_step(keyboard_action, mouse_action)

    def execute_streaming_clear(self) -> dict[str, Any]:
        self.pipeline.streaming_clear()
        return {"status": "cleared"}

    def merge_lora_weights(self) -> dict[str, Any]:
        if isinstance(self.pipeline, LoRAPipeline):
            self.pipeline.merge_lora_weights()
            return {"status": "lora_adapter_merged"}
        return {"status": "failed: pipeline is not a LoRAPipeline"}
