from __future__ import annotations

from .registry import register_objective


@register_objective("token_grpo")
class TokenGRPOObjective:
    name = "token_grpo"

    def __init__(
        self,
        enable_length_penalty: bool = True,
        enable_token_utilisation_reward: bool = False,
        reward_mode: str = "additive",
        correctness_weight: float = 1.0,
        length_penalty_lambda: float = 1.0,
        stage2_length_penalty_lambda: float | None = None,
        stage2_start_step: int | None = None,
        stage2_start_epoch: float | None = None,
        length_penalty_schedule_min: float | None = None,
        length_penalty_schedule_max: float | None = None,
        length_penalty_schedule_begin_ratio: float | None = None,
        length_penalty_schedule_end_ratio: float | None = None,
        length_penalty_interaction: str = "correctness_length",
        strict_format_gate: bool = True,
        non_strict_penalty: float = -1.0,
        **kwargs,
    ):
        del kwargs
        self.enable_length_penalty = bool(enable_length_penalty)
        self.enable_token_utilisation_reward = bool(enable_token_utilisation_reward)
        self.reward_mode = reward_mode
        self.correctness_weight = float(correctness_weight)
        self.length_penalty_lambda = float(length_penalty_lambda)
        self.stage2_length_penalty_lambda = (
            None
            if stage2_length_penalty_lambda is None
            else float(stage2_length_penalty_lambda)
        )
        self.stage2_start_step = (
            None if stage2_start_step is None else int(stage2_start_step)
        )

        sched_keys = (
            length_penalty_schedule_min,
            length_penalty_schedule_max,
            length_penalty_schedule_begin_ratio,
            length_penalty_schedule_end_ratio,
        )
        sched_set = sum(1 for x in sched_keys if x is not None)
        if sched_set not in (0, 4):
            raise ValueError(
                "length_penalty_schedule_* requires all of: length_penalty_schedule_min, "
                "length_penalty_schedule_max, length_penalty_schedule_begin_ratio, "
                "length_penalty_schedule_end_ratio (fractions of total optimizer steps, 0..1)."
            )
        self.length_penalty_schedule_min = (
            None if length_penalty_schedule_min is None else float(length_penalty_schedule_min)
        )
        self.length_penalty_schedule_max = (
            None if length_penalty_schedule_max is None else float(length_penalty_schedule_max)
        )
        self.length_penalty_schedule_begin_ratio = (
            None
            if length_penalty_schedule_begin_ratio is None
            else float(length_penalty_schedule_begin_ratio)
        )
        self.length_penalty_schedule_end_ratio = (
            None
            if length_penalty_schedule_end_ratio is None
            else float(length_penalty_schedule_end_ratio)
        )

        if self._length_penalty_schedule_enabled():
            br = self.length_penalty_schedule_begin_ratio
            er = self.length_penalty_schedule_end_ratio
            assert br is not None and er is not None
            if not (0.0 <= br <= 1.0 and 0.0 <= er <= 1.0):
                raise ValueError(
                    "length_penalty_schedule_begin_ratio and length_penalty_schedule_end_ratio "
                    "must be within [0, 1]."
                )
            if er < br:
                raise ValueError(
                    "length_penalty_schedule_end_ratio must be >= length_penalty_schedule_begin_ratio."
                )

        if stage2_start_epoch is not None:
            raise ValueError(
                "stage2_start_epoch is removed; use stage2_start_step (optimizer step at which "
                "stage2_length_penalty_lambda applies)."
            )

        if self.stage2_length_penalty_lambda is not None and self.stage2_start_step is None:
            raise ValueError(
                "stage2_length_penalty_lambda requires stage2_start_step (training step to switch)."
            )

        if self._length_penalty_schedule_enabled() and self.stage2_length_penalty_lambda is not None:
            raise ValueError(
                "Use either length_penalty_schedule_* (ramp) or stage2_length_penalty_lambda / "
                "stage2_start_step, not both."
            )

        self.length_penalty_interaction = length_penalty_interaction
        self.strict_format_gate = bool(strict_format_gate)
        self.non_strict_penalty = float(non_strict_penalty)
        allowed_modes = {"additive", "weighted_length_penalty"}
        if self.reward_mode not in allowed_modes:
            allowed = ", ".join(sorted(allowed_modes))
            raise ValueError(
                f"Unknown reward_mode '{self.reward_mode}'. Allowed: {allowed}"
            )
        allowed_interactions = {"correctness_length", "correctness_length_format"}
        if self.length_penalty_interaction not in allowed_interactions:
            allowed = ", ".join(sorted(allowed_interactions))
            raise ValueError(
                "Unknown length_penalty_interaction "
                f"'{self.length_penalty_interaction}'. Allowed: {allowed}"
            )

        if self.reward_mode == "additive":
            if self._length_penalty_schedule_enabled():
                raise ValueError(
                    "length_penalty_schedule_* applies only to reward_mode=weighted_length_penalty."
                )
            if self.stage2_length_penalty_lambda is not None:
                raise ValueError(
                    "stage2_length_penalty_lambda applies only to reward_mode=weighted_length_penalty."
                )

    def _length_penalty_schedule_enabled(self) -> bool:
        return (
            self.length_penalty_schedule_min is not None
            and self.length_penalty_schedule_max is not None
            and self.length_penalty_schedule_begin_ratio is not None
            and self.length_penalty_schedule_end_ratio is not None
        )

    def _schedule_step_bounds(self, trainer_state) -> tuple[int, int] | None:
        """Map schedule ratios to absolute steps using TrainerState.max_steps."""
        if trainer_state is None:
            return None
        total = int(getattr(trainer_state, "max_steps", 0) or 0)
        if total <= 0:
            return None
        br = self.length_penalty_schedule_begin_ratio
        er = self.length_penalty_schedule_end_ratio
        if br is None or er is None:
            return None
        begin = int(round(float(br) * total))
        end = int(round(float(er) * total))
        begin = max(0, min(begin, total))
        end = max(0, min(end, total))
        return begin, end

    def effective_length_penalty_lambda(
        self, global_step: int | None, *, trainer_state=None
    ) -> float:
        """λ used to scale the length interaction term in weighted_length_penalty mode."""
        step = 0 if global_step is None else max(0, int(global_step))

        if self._length_penalty_schedule_enabled():
            return self._scheduled_length_penalty_lambda(step, trainer_state)

        if self.stage2_length_penalty_lambda is not None:
            assert self.stage2_start_step is not None
            if step >= self.stage2_start_step:
                return float(self.stage2_length_penalty_lambda)
            return float(self.length_penalty_lambda)

        return float(self.length_penalty_lambda)

    def _scheduled_length_penalty_lambda(self, step: int, trainer_state) -> float:
        lo = self.length_penalty_schedule_min
        hi = self.length_penalty_schedule_max
        assert lo is not None and hi is not None
        bounds = self._schedule_step_bounds(trainer_state)
        if bounds is None:
            return float(lo)
        a, b = bounds
        if step < a:
            return float(lo)
        if step >= b:
            return float(hi)
        if b <= a:
            return float(hi)
        t = (step - a) / (b - a)
        return float(lo + t * (hi - lo))

    def reward_names(self) -> list[str]:
        names = [
            "format_tag_reward",
            "gsm8k_correctness_reward",
        ]
        if self.enable_length_penalty:
            names.append("length_penalty_reward")
        if self.enable_token_utilisation_reward:
            names.append("token_utilisation_reward")
        return names

    def combine_rewards(
        self,
        reward_outputs: dict[str, list[float]],
        objective_extra: list[float],
        *,
        global_step: int | None = None,
        trainer_state=None,
    ) -> list[float]:
        format_scores = reward_outputs.get("format_tag_reward", [])
        del objective_extra

        if self.reward_mode == "additive":
            if not reward_outputs:
                return []
            width = len(list(reward_outputs.values())[0])
            totals = [0.0] * width
            for name, scores in reward_outputs.items():
                if len(scores) != width:
                    raise ValueError("Reward functions returned inconsistent lengths.")
                weight = 1.0
                if name == "gsm8k_correctness_reward":
                    weight = self.correctness_weight
                elif name == "length_penalty_reward":
                    weight = self.length_penalty_lambda
                totals = [a + b * weight for a, b in zip(totals, scores, strict=True)]
            if self.strict_format_gate:
                gated: list[float] = []
                for idx, total in enumerate(totals):
                    if float(format_scores[idx]) > 0.5:
                        gated.append(float(total))
                    else:
                        gated.append(self.non_strict_penalty)
                return gated
            return totals

        # weighted_length_penalty:
        # default: R_total = R_correctness + lambda * (R_correctness * R_length) + R_format
        # alt:     R_total = R_correctness + lambda * (R_correctness * R_length * R_format) + R_format
        correctness_scores = reward_outputs.get("gsm8k_correctness_reward", [])
        if len(format_scores) != len(correctness_scores):
            raise ValueError("format_tag_reward and gsm8k_correctness_reward must align.")

        if self.enable_length_penalty:
            length_scores = reward_outputs.get(
                "length_penalty_reward", [0.0] * len(correctness_scores)
            )
            if len(length_scores) != len(correctness_scores):
                raise ValueError("length_penalty_reward must align with core rewards.")
        else:
            length_scores = [0.0] * len(correctness_scores)
        token_utilisation_scores = reward_outputs.get(
            "token_utilisation_reward", [0.0] * len(correctness_scores)
        )
        if len(token_utilisation_scores) != len(correctness_scores):
            raise ValueError("token_utilisation_reward must align with core rewards.")

        lam = self.effective_length_penalty_lambda(global_step, trainer_state=trainer_state)
        totals: list[float] = []
        for idx in range(len(correctness_scores)):
            r_correctness = float(correctness_scores[idx])
            r_format = float(format_scores[idx])
            r_length = float(length_scores[idx])
            if self.strict_format_gate and r_format <= 0.5:
                totals.append(self.non_strict_penalty)
                continue
            interaction = r_correctness * r_length
            if self.length_penalty_interaction == "correctness_length_format":
                interaction *= r_format
            total = (
                self.correctness_weight * r_correctness
                + lam * interaction
                + r_format
                + float(token_utilisation_scores[idx])
            )
            totals.append(total)
        return totals

    def extra_reward(
        self,
        prompts: list[str],
        completions: list[str],
        references: list[str],
        metadata: list[dict],
    ) -> list[float]:
        del prompts, references, metadata
        return [0.0 for _ in completions]


@register_objective("latent_neuralese")
class LatentNeuraleseObjective:
    name = "latent_neuralese"

    def __init__(self, representation_key: str = "hidden_state", **kwargs):
        self.representation_key = representation_key
        self.kwargs = kwargs

    def reward_names(self) -> list[str]:
        # Keep token-level rewards while you bootstrap latent objectives.
        return ["format_tag_reward"]

    def extra_reward(
        self,
        prompts: list[str],
        completions: list[str],
        references: list[str],
        metadata: list[dict],
    ) -> list[float]:
        del prompts, references, metadata
        # Baseline no-op: replace with latent-space scoring from activations.
        # This is intentionally isolated so you can iterate without touching trainer internals.
        return [0.0 for _ in completions]
