"""
Cartesia MCP Server (audivi fork, SDK 3.x compat, trimmed toolset).

Scope of this fork: only the tools needed to evaluate voice clones for the
Audivi RLC demo — text_to_speech, list_voices, get_voice, clone_voice.
The upstream infill / voice_change / localize / delete / update tools were
removed; they can be re-added once the SDK 3.x signatures settle.

Key compat changes vs. upstream 0.1.6:
- cartesia.core.* imports removed (module gone in SDK 3.x)
- request_options parameter dropped from every tool (FastMCP can't json-schema a Callable field)
- client.tts.bytes signature updated (SDK 3.x: kwargs-only, VoiceSpecifierParam)
- client.voices.list returns SyncCursorIDPage; we flatten to list[Voice]
- result.dict() replaced with result.model_dump() (Pydantic v2)
- client.voices.clone no longer takes `mode` (dropped in 3.x)
"""

import os
import typing
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from cartesia import Cartesia
from cartesia.types import (
    GenderPresentation,
    RawEncoding,
    SupportedLanguage,
)

from cartesia_mcp.custom_types import GeneratedAudioResult
from cartesia_mcp.utils import create_output_file

load_dotenv()

CARTESIA_API_KEY = os.getenv("CARTESIA_API_KEY")
if not CARTESIA_API_KEY:
    raise ValueError("CARTESIA_API_KEY is required")

OUTPUT_DIRECTORY = os.getenv("OUTPUT_DIRECTORY", ".")

client = Cartesia(api_key=CARTESIA_API_KEY)
mcp = FastMCP("Cartesia")


OutputContainer = typing.Literal["raw", "wav", "mp3"]


def _build_output_format(
    container: OutputContainer,
    sample_rate: int,
    encoding: typing.Optional[RawEncoding],
    bit_rate: typing.Optional[int],
) -> dict:
    """Build the SDK 3.x output_format TypedDict from flat parameters.

    SDK 3.x OutputFormat is a union of Raw / Wav / MP3 variants. We assemble
    the dict shape here so MCP callers pass flat scalars instead of a nested union.
    """
    if container == "mp3":
        if bit_rate is None:
            raise ValueError("bit_rate is required for mp3 container")
        return {"container": "mp3", "sample_rate": sample_rate, "bit_rate": bit_rate}
    if encoding is None:
        raise ValueError(f"encoding is required for {container} container")
    return {"container": container, "sample_rate": sample_rate, "encoding": encoding}


@mcp.tool(description="""
    Generate speech audio from text using Cartesia's TTS API.

    Parameters
    ----------
    transcript : str
        The text to synthesize.
    voice_id : str
        The Cartesia voice ID to synthesize with (from list_voices or clone_voice).
    container : "raw" | "wav" | "mp3"
        Output audio container.
    sample_rate : int
        Output sample rate in Hz (e.g. 24000 for wav/raw, 44100 for mp3).
    encoding : str, optional
        Required for "raw" and "wav" containers (e.g. "pcm_s16le").
    bit_rate : int, optional
        Required for "mp3" container (e.g. 128000).
    model_id : str, optional
        The Cartesia TTS model. Defaults to "sonic-3".
    language : str, optional
        BCP-47 language code (e.g. "en").
    duration : float, optional
        Max duration in seconds; usually unnecessary.

    Returns
    -------
    GeneratedAudioResult
        file_path of the written audio.
    """)
def text_to_speech(
    transcript: str,
    voice_id: str,
    container: OutputContainer,
    sample_rate: int,
    encoding: typing.Optional[RawEncoding] = None,
    bit_rate: typing.Optional[int] = None,
    model_id: str = "sonic-3",
    language: typing.Optional[SupportedLanguage] = None,
    duration: typing.Optional[float] = None,
) -> GeneratedAudioResult:
    output_format = _build_output_format(container, sample_rate, encoding, bit_rate)
    voice: dict = {"mode": "id", "id": voice_id}

    kwargs: dict = {
        "model_id": model_id,
        "output_format": output_format,
        "transcript": transcript,
        "voice": voice,
    }
    if language is not None:
        kwargs["language"] = language
    if duration is not None:
        kwargs["duration"] = duration

    chunks = client.tts.bytes(**kwargs)

    output_file = create_output_file(OUTPUT_DIRECTORY, "text_to_speech", container)
    audio_bytes = b"".join(chunks)
    output_file.write_bytes(audio_bytes)

    return GeneratedAudioResult(file_path=str(output_file))


@mcp.tool(description="""
    Clone a voice from an audio clip. Returns the new voice's metadata (including voice_id).

    Parameters
    ----------
    file_path : str
        Absolute path to a reference audio file (WAV, FLAC, etc.).
    name : str
        Name for the new voice.
    language : str
        BCP-47 language code (e.g. "en").
    description : str, optional
        Human-readable description.
    base_voice_id : str, optional
        Existing Cartesia voice to use as base.

    Returns
    -------
    VoiceMetadata
    """)
def clone_voice(
    file_path: str,
    name: str,
    language: SupportedLanguage,
    description: typing.Optional[str] = None,
    base_voice_id: typing.Optional[str] = None,
) -> dict:
    with open(file_path, "rb") as fh:
        kwargs: dict = {
            "clip": fh,
            "name": name,
            "language": language,
        }
        if description is not None:
            kwargs["description"] = description
        if base_voice_id is not None:
            kwargs["base_voice_id"] = base_voice_id
        result = client.voices.clone(**kwargs)
    return result.model_dump()


@mcp.tool(description="""
    Get metadata for a specific voice by ID.

    Parameters
    ----------
    voice_id : str

    Returns
    -------
    Voice
    """)
def get_voice(voice_id: str) -> dict:
    result = client.voices.get(id=voice_id)
    return result.model_dump()


@mcp.tool(description="""
    List voices in the Cartesia account, with optional filters. Returns a flat list
    (pagination unwrapped server-side; set limit to bound the result size).

    Parameters
    ----------
    limit : int, optional
        Max voices per page (1-100). Defaults to 10.
    starting_after : str, optional
        Pagination cursor — return voices after this voice_id.
    ending_before : str, optional
        Pagination cursor — return voices before this voice_id.
    is_owner : bool, optional
        Only voices owned by the current user.
    gender : str, optional
        Filter by gender presentation.
    q : str, optional
        Free-text search.

    Returns
    -------
    list[Voice]
    """)
def list_voices(
    limit: typing.Optional[int] = 10,
    starting_after: typing.Optional[str] = None,
    ending_before: typing.Optional[str] = None,
    is_owner: typing.Optional[bool] = None,
    gender: typing.Optional[GenderPresentation] = None,
    q: typing.Optional[str] = None,
) -> list[dict]:
    kwargs: dict = {}
    if limit is not None:
        kwargs["limit"] = limit
    if starting_after is not None:
        kwargs["starting_after"] = starting_after
    if ending_before is not None:
        kwargs["ending_before"] = ending_before
    if is_owner is not None:
        kwargs["is_owner"] = is_owner
    if gender is not None:
        kwargs["gender"] = gender
    if q is not None:
        kwargs["q"] = q

    page = client.voices.list(**kwargs)
    return [v.model_dump() for v in page]


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
