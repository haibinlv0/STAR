"""
On-policy distillation trainer that extends RayPPOTrainer.
Uses a fixed teacher model as ref model for distillation.
"""

from verl.trainer.ppo.ray_trainer import RayPPOTrainer, Role
from verl import DataProto


class OnPolicyDistillTrainer(RayPPOTrainer):
    """On-policy distillation trainer that extends RayPPOTrainer."""

    def __init__(self, *args, **kwargs):
        """Initialize the on-policy distillation trainer.
        
        Args are identical to RayPPOTrainer.__init__()
        """
        super().__init__(*args, **kwargs)
        self.teacher_wg = None
        # Force use_reference_policy to True so that ref_log_prob is computed
        # This must be set in __init__ before fit() is called
        self.use_reference_policy = True
        
        # Add Role.RefPolicy to role_worker_mapping so that parent's init_workers() can create it
        # Teacher uses the same worker class as actor_rollout
        actor_role = Role.ActorRolloutRef if (
            self.config.algorithm.use_kl_in_reward or self.config.actor_rollout_ref.actor.use_kl_loss
        ) else Role.ActorRollout
        
        if Role.RefPolicy not in self.role_worker_mapping:
            # Use the same worker class as actor_rollout for teacher
            self.role_worker_mapping[Role.RefPolicy] = self.role_worker_mapping[actor_role]
        
    def init_workers(self):
        """Initialize workers including teacher model worker group as ref model."""
        # Check if teacher model is configured
        teacher_model_path = self.config.actor_rollout_ref.get("teacher_model", {}).get("path", None)
        if teacher_model_path is None:
            raise ValueError(
                "teacher_model.path must be set in config.actor_rollout_ref.teacher_model.path "
                "for OnPolicyDistillTrainer"
            )
        
        # Ensure Role.RefPolicy is mapped to global_pool (needed for resource pool creation)
        if Role.RefPolicy not in self.resource_pool_manager.mapping:
            self.resource_pool_manager.mapping[Role.RefPolicy] = "global_pool"
        
        # Call parent's init_workers - it will detect teacher_model.path and use it for ref_policy
        super().init_workers()
        
        # Verify that teacher (ref_policy_wg) was successfully initialized
        if self.ref_policy_wg is None:
            raise RuntimeError(
                "Teacher model (ref_policy_wg) was not initialized. "
                "This should not happen in OnPolicyDistillTrainer. "
                "Check that teacher_model.path is correctly configured."
            )
        
        # Get the teacher worker group (already registered as Role.RefPolicy)
        self.teacher_wg = self.ref_policy_wg

    def _replace_eos_token_for_teacher(self, batch):
        """Adapt the first response EOS token for the teacher without modifying the student batch.

        The aligned token in ``input_ids`` is updated in the copied batch because the
        teacher forward pass consumes ``input_ids`` rather than ``responses``.
        
        Args:
            batch: DataProto containing input_ids and responses
            
        Returns:
            DataProto: A copy of batch with token IDs replaced in responses only
        """
        ENDOFTEXT_TOKEN_ID = 151643
        IM_END_TOKEN_ID = 151645

        if batch.batch is not None:
            batch_td_clone = batch.batch.clone()
        else:
            batch_td_clone = None

        if batch_td_clone is not None and "responses" in batch_td_clone:
            responses = batch_td_clone["responses"]
            original_shape = responses.shape

            for i in range(responses.shape[0]):
                matches = (responses[i] == ENDOFTEXT_TOKEN_ID).nonzero(as_tuple=True)[0]
                if len(matches) > 0:
                    first_match_idx = matches[0].item()
                    responses[i, first_match_idx] = IM_END_TOKEN_ID

                    if "input_ids" in batch_td_clone:
                        input_ids = batch_td_clone["input_ids"]
                        seq_len = input_ids.shape[1]
                        resp_len = responses.shape[1]
                        if seq_len >= resp_len:
                            offset = seq_len - resp_len
                            input_idx = offset + first_match_idx
                            if input_ids[i, input_idx] == ENDOFTEXT_TOKEN_ID:
                                input_ids[i, input_idx] = IM_END_TOKEN_ID
                        else:
                            raise ValueError(
                                f"input_ids length ({seq_len}) is shorter than responses length ({resp_len})"
                            )
            
            assert responses.shape == original_shape, (
                f"responses tensor shape changed after EOS token replacement: "
                f"original={original_shape}, after={responses.shape}"
            )
        
        batch_copy = DataProto(
            batch=batch_td_clone,
            non_tensor_batch=batch.non_tensor_batch.copy() if batch.non_tensor_batch else {},
            meta_info=batch.meta_info.copy() if batch.meta_info else {},
        )
        
        return batch_copy

    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        """Compute ref_log_prob using teacher model instead of default ref model.
        
        The teacher model is registered as Role.RefPolicy in init_workers(),
        so self.ref_policy_wg already points to the teacher model.
        
        Before computing log probabilities, replaces <|endoftext|> with <|im_end|>
        in responses for teacher model compatibility. The original batch is not modified,
        so student model can safely use the original batch.
        """
        # Verify teacher is initialized
        if self.ref_policy_wg is None or self.teacher_wg is None:
            raise RuntimeError(
                "Teacher model (ref_policy_wg) is not initialized. "
                "This should not happen in OnPolicyDistillTrainer. "
                "Ensure init_workers() was called successfully."
            )
        
        # Replace EOS token for teacher model (creates a copy, doesn't modify original batch)
        # This ensures teacher model receives <|im_end|> instead of <|endoftext|>
        batch_for_teacher = self._replace_eos_token_for_teacher(batch)
        
        # self.ref_policy_wg is already set to teacher_wg in init_workers()
        # Call parent's method with the modified batch (original batch is unchanged)
        return super()._compute_ref_log_prob(batch_for_teacher)
