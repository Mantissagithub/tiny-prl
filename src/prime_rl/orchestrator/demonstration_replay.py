import msgspec

from prime_rl.configs.orchestrator import DemonstrationReplayConfig
from prime_rl.transports.batch.types import TrainingSample


class Demonstration(msgspec.Struct):
    token_ids: list[int]
    loss_mask: list[bool]


class DemonstrationReplay:
    def __init__(self, config: DemonstrationReplayConfig, seq_len: int):
        decoder = msgspec.json.Decoder(Demonstration)
        self.samples_per_step = config.samples_per_step
        self.samples = []
        with config.path.open("rb") as file:
            for line_number, line in enumerate(file, start=1):
                row = decoder.decode(line)
                size = len(row.token_ids)
                if size != len(row.loss_mask) or not 2 <= size <= seq_len or not any(row.loss_mask[1:]):
                    raise ValueError(f"{config.path}:{line_number}: invalid demonstration length or target mask")
                if row.loss_mask[0] or min(row.token_ids) < 0:
                    raise ValueError(f"{config.path}:{line_number}: invalid token IDs or first-token mask")
                self.samples.append(
                    TrainingSample(
                        token_ids=row.token_ids,
                        mask=row.loss_mask,
                        logprobs=[0.0] * size,
                        temperatures=[1.0] * size,
                        env_name="demonstration_replay",
                        rl_weights=[0.0] * size,
                        ce_weights=[config.weight if target else 0.0 for target in row.loss_mask],
                    )
                )
        if not self.samples:
            raise ValueError(f"{config.path}: empty demonstration dataset")

    def for_step(self, step: int) -> list[TrainingSample]:
        start = (step - 1) * self.samples_per_step
        return [self.samples[index % len(self.samples)] for index in range(start, start + self.samples_per_step)]
