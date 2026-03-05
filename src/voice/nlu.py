"""NLU — Natural Language Understanding for voice commands.

Extracts intent and entities from transcribed voice input,
routing to the appropriate agent workflow.

Part of the Voice AI pipeline: ASR → NLU → action → response
"""

from langchain_core.output_parsers import JsonOutputParser
from langchain.prompts import ChatPromptTemplate

from src.llm_provider import get_llm

NLU_PROMPT = """Analyze the following transcribed voice input from a healthcare administrator.
Extract the intent and any relevant entities.

Transcribed text: "{text}"

Respond in JSON format:
{{
    "intent": "one of: check_eligibility, review_claim, patient_lookup, guideline_search, general_question",
    "entities": {{
        "patient_name": "extracted patient name or null",
        "patient_id": "extracted patient ID or null",
        "procedure": "extracted procedure/service or null",
        "condition": "extracted medical condition or null",
        "claim_id": "extracted claim ID or null"
    }},
    "reformulated_query": "a clear, structured version of the user's request for the agent",
    "confidence": "HIGH, MEDIUM, or LOW"
}}"""


def extract_intent(text: str) -> dict:
    """Extract intent and entities from text.

    Args:
        text: Transcribed text from ASR.

    Returns:
        Dict with intent, entities, reformulated query, and confidence.
    """
    llm = get_llm(temperature=0.0)

    prompt = ChatPromptTemplate.from_template(NLU_PROMPT)
    parser = JsonOutputParser()

    chain = prompt | llm | parser

    try:
        result = chain.invoke({"text": text})
        return result
    except Exception as e:
        # Fallback: treat as general question
        return {
            "intent": "general_question",
            "entities": {},
            "reformulated_query": text,
            "confidence": "LOW",
            "error": str(e),
        }


def process_voice_input(audio_path: str) -> dict:
    """Full voice pipeline: ASR → NLU → structured output.

    Args:
        audio_path: Path to audio file.

    Returns:
        Dict with transcription, intent, entities, and query for the agent.
    """
    from src.voice.asr import transcribe_audio

    # Step 1: ASR
    transcription = transcribe_audio(audio_path)

    # Step 2: NLU
    nlu_result = extract_intent(transcription["text"])

    return {
        "transcription": transcription["text"],
        "language": transcription["language"],
        "intent": nlu_result.get("intent", "general_question"),
        "entities": nlu_result.get("entities", {}),
        "agent_query": nlu_result.get("reformulated_query", transcription["text"]),
        "confidence": nlu_result.get("confidence", "LOW"),
    }
