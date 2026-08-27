import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.models.registry import validate_runner_model_config


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        validate_runner_model_config(config)
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        self.last_execution_metrics = None
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> int:
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq.seq_id

    def abort_request(self, seq_id: int) -> bool:
        return self.scheduler.abort(seq_id)

    def execute_step(self):
        scheduler_output = self.scheduler.schedule()
        scheduled_seqs = self.scheduler.get_pending_sequences(
            scheduler_output.step_id
        )
        try:
            runner_output = self.model_runner.call(
                "run", scheduler_output
            )
            self.scheduler.commit_step(scheduler_output, runner_output)
            self.last_execution_metrics = (
                runner_output.execution_metrics
            )
        except BaseException:
            if self.scheduler.has_pending_step(scheduler_output.step_id):
                self.scheduler.rollback_step(scheduler_output.step_id)
            raise
        return scheduled_seqs, scheduler_output

    def step(self):
        scheduled_seqs, scheduler_output = self.execute_step()
        outputs = [
            (seq.seq_id, seq.completion_token_ids)
            for seq in scheduled_seqs if seq.is_finished
        ]
        return outputs, scheduler_output.total_num_scheduled_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if use_tqdm:
                throughput = num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Throughput": f"{int(throughput)}tok/s",
                })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        if use_tqdm:
            pbar.close()
        return outputs

    def generate_stream(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
    ):
        """Generator that yields partial results after each decode step.

        这个辅助生成器会自己驱动 scheduler/model_runner，只适合离线实验；
        HTTP serving 必须使用 serve.py 里的统一 generation_loop，避免多个
        handler 并发进入 GPU 推理路径，破坏连续批处理语义。
        """
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        yielded_text = {}  # seq_id -> text already yielded

        while not self.is_finished():
            all_seqs, _ = self.execute_step()

            for seq in all_seqs:
                prev_text = yielded_text.get(seq.seq_id, "")
                full_text = self.tokenizer.decode(seq.completion_token_ids)
                new_text = full_text[len(prev_text):]
                if not new_text and not seq.is_finished:
                    continue
                yielded_text[seq.seq_id] = full_text
                yield {
                    "request_id": seq.seq_id,
                    "text": new_text,
                    "finished": seq.is_finished,
                }
