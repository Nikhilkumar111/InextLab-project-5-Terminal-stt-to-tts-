from dotenv import load_dotenv

from livekit import agents
from livekit.agents import AgentServer, AgentSession, Agent
from livekit.plugins import deepgram, google, silero

# Load environment variables
load_dotenv(".env.local")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a helpful voice AI assistant. "
                "Keep answers short, clear, and friendly."
            )
        )


# Create Agent server
server = AgentServer()



@server.rtc_session()
async def voice_assistant(ctx: agents.JobContext):
    session = AgentSession(
        # 🎙️ Speech to Text (Deepgram)
        stt=deepgram.STTv2(
           model="flux-general-en",
           eager_eot_threshold=0.4,
        ),

        # 🧠 LLM (Google Gemini)
        llm=google.LLM(
            model="gemini-2.5-flash",
        ),

        # 🔊 Text to Speech (Deepgram)
        tts=deepgram.TTS(
            model="aura-2-asteria-en",
        ),

        # Voice Activity Detection
        vad=silero.VAD.load(),
    )

    await session.start(
        room=ctx.room,
        agent=Assistant(),
    )

    await session.generate_reply(
        instructions="Greet the user and ask how you can help."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
