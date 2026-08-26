from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    # 256 tokens per block
    block_size = 256
    # Sequnce ID generator
    # start from 0, increment by 1 for each new sequence
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        # keep a copy of the token ids
        # token id is an integer referencing a token in the vocabulary
        # example: [101, 1102, 302, 552]
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        # number of tokens in the sequence, including prompt and completion tokens
        self.num_tokens = len(self.token_ids)
        # only record the number of prompt tokens
        self.num_prompt_tokens = len(token_ids)
        # Tokens restored through prefix caching. This is cache state, not the
        # scheduler's execution frontier.
        self.num_cached_tokens = 0
        # Unified request-level execution frontier and optional future tokens.
        self.num_computed_tokens = 0
        self.spec_token_ids: list[int] = []
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        # used to get the token id at the given index
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_tokens_with_spec(self):
        return self.num_tokens + len(self.spec_token_ids)

    @property
    def target_num_tokens(self):
        return self.num_tokens_with_spec

    @property
    def num_pending_tokens(self):
        return self.target_num_tokens - self.num_computed_tokens

    def set_num_computed_tokens(self, value: int):
        if value < 0 or value > self.target_num_tokens:
            raise ValueError(
                "num_computed_tokens must be in [0, target_num_tokens], "
                f"got {value} for target {self.target_num_tokens}"
            )
        self.num_computed_tokens = value

    @property
    def num_cached_blocks(self):
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self):
        # upper bound of the number of blocks
        # if the last block is not full
        # it still counts as a block
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        return (
            self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens,
            self.num_computed_tokens, self.spec_token_ids, self.block_table,
            self.token_ids if self.num_completion_tokens == 0 else self.last_token,
        )

    def __setstate__(self, state):
        (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens,
         self.num_computed_tokens, self.spec_token_ids, self.block_table) = state[:-1]
        if self.num_completion_tokens == 0:
            self.token_ids = state[-1]
        else:
            self.last_token = state[-1]
