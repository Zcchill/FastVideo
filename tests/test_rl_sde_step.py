import torch

from fastvideo.pipelines.stages.denoising import sde_step_with_logprob


class _Scheduler:
    def __init__(self, sigmas: list[float]) -> None:
        self.sigmas = torch.tensor(sigmas)
        self.config = type("Config", (), {"eta": None})()

    def index_for_timestep(self, timestep: float) -> int:
        return int(timestep)


def test_dance_sde_uses_explicit_eta() -> None:
    scheduler = _Scheduler([0.8, 0.6])
    sample = torch.ones(1, 1, 1, 1, 1)
    model_output = torch.full_like(sample, 0.25)
    prev_sample = torch.full_like(sample, 0.9)

    _, log_prob, mean, transition_std = sde_step_with_logprob(
        scheduler,
        model_output,
        0.0,
        sample,
        prev_sample=prev_sample,
        eta=0.7,
        sde_type="dance",
    )

    sigma = torch.tensor(0.8)
    dsigma = torch.tensor(-0.2)
    diffusion_coeff = torch.tensor(0.7)
    expected_mean = (
        sample * (1 + diffusion_coeff**2 / (2 * sigma) * dsigma)
        + model_output
        * (1 + diffusion_coeff**2 * (1 - sigma) / (2 * sigma))
        * dsigma
    )
    expected_std = diffusion_coeff * torch.sqrt(-dsigma)

    torch.testing.assert_close(mean, expected_mean)
    torch.testing.assert_close(transition_std.squeeze(), expected_std)
    assert torch.isfinite(log_prob).all()


def test_flow_sde_first_step_uses_second_sigma_as_guard() -> None:
    scheduler = _Scheduler([1.0, 0.7])
    sample = torch.ones(1, 1, 1, 1, 1)
    model_output = torch.zeros_like(sample)
    prev_sample = torch.full_like(sample, 0.95)

    _, log_prob, _, transition_std = sde_step_with_logprob(
        scheduler,
        model_output,
        0.0,
        sample,
        prev_sample=prev_sample,
        eta=0.5,
        sde_type="flow",
    )

    expected_coeff = torch.sqrt(torch.tensor(1.0 / (1.0 - 0.7))) * 0.5
    expected_std = expected_coeff * torch.sqrt(torch.tensor(0.3))

    torch.testing.assert_close(transition_std.squeeze(), expected_std)
    assert torch.isfinite(log_prob).all()
