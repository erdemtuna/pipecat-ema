#
# Copyright (c) 2026, Erdem Tuna
#
# SPDX-License-Identifier: Apache-2.0
#

"""Turkish voice agent that speaks with EMA Lightning.

Deepgram transcribes the user, OpenAI answers in Turkish, and EMA Lightning
speaks the answer locally, on CPU or GPU. EMA Lightning reads numbers, amounts
and dates aloud itself, so the LLM's text goes to it as written. Interrupt the
bot while it talks: synthesis stops and it listens.

Run it::

    uv sync --group examples
    cp examples/env.example .env   # and fill in the keys
    uv run examples/voice-agent-turkish.py

then open http://localhost:7860/client and allow the microphone. The first run
downloads the EMA Lightning weights from Hugging Face.
"""

import os

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.utils.text.transforms import strip_markdown
from pipecat.workers.runner import WorkerRunner

from pipecat_ema import EMATTSService

load_dotenv(override=True)

transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
}

SYSTEM_INSTRUCTION = (
    "Sen Türkçe konuşan bir bankacılık asistanısın. Yanıtların sesli okunacak; emoji, "
    "madde işareti veya biçimlendirme kullanma. Tutarları, tarihleri ve saatleri rakamla "
    "yaz (örneğin 2.500 TL, 05.03.2026, 14:30). Kısa ve yardımsever yanıt ver."
)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    stt = DeepgramSTTService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        settings=DeepgramSTTService.Settings(language=Language.TR),
    )

    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(system_instruction=SYSTEM_INSTRUCTION),
    )

    tts = EMATTSService(
        device=os.getenv("EMA_DEVICE") or "auto",  # "cpu", "cuda" or "cuda:N"
        settings=EMATTSService.Settings(speed=float(os.getenv("EMA_SPEED") or 1.0)),
        text_transforms=[("*", strip_markdown)],
    )

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        context.add_message(
            {
                "role": "developer",
                "content": (
                    "Kullanıcıyı selamla ve hesabındaki 2.500 TL bakiyenin son ödeme "
                    "tarihinin 05.03.2026 olduğunu söyle."
                ),
            }
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
