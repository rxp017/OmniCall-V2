"""
Hot-Path Deterministic HITAM <75% Attendance FSM (`v2/fsm.py`).

States (confirmed with user):
`GREETING -> ATTENDANCE_NOTICE -> WAIT_REPLY -> [CONFIRM_PARENT | ACKNOWLEDGE | REPEAT | CALLBACK_REQUEST | QUESTION | UNCLEAR | DECLINE] -> GOODBYE`

Safety & Latency Guarantees:
1. ~0.5-2.0 ms pure CPU intent resolution (0 LLM tokens) across Telugu (`te`),
   Hindi (`hi`), English (`en`), Tenglish, and Hinglish.
2. Monotonic `turn_epoch` guard prevents stale ASR transcripts from mutating
   state after a `DECLINE` / `GOODBYE` hangup or barge-in interruption
   (eliminating the decline-state race condition).
3. Tracks call listen duration against the 12-second HITAM threshold from
   `voice_broadcast_demo/main.py` (`Informed` vs `Answered but not listened`).
"""

from __future__ import annotations

import enum
import re
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .config import EARLY_HANGUP_THRESHOLD_SEC, AttendanceCallContext, SupportedLang
from .lid import normalize_multilingual_text


class FSMState(str, enum.Enum):
    GREETING = "GREETING"
    ATTENDANCE_NOTICE = "ATTENDANCE_NOTICE"
    WAIT_REPLY = "WAIT_REPLY"
    CONFIRM_PARENT = "CONFIRM_PARENT"
    ACKNOWLEDGE = "ACKNOWLEDGE"
    REPEAT = "REPEAT"
    CALLBACK_REQUEST = "CALLBACK_REQUEST"
    QUESTION = "QUESTION"
    UNCLEAR = "UNCLEAR"
    DECLINE = "DECLINE"
    GOODBYE = "GOODBYE"


class CallerIntent(str, enum.Enum):
    CONFIRM_PARENT = "CONFIRM_PARENT"
    ACKNOWLEDGE = "ACKNOWLEDGE"
    REPEAT = "REPEAT"
    CALLBACK_REQUEST = "CALLBACK_REQUEST"
    QUESTION = "QUESTION"
    DECLINE = "DECLINE"
    UNCLEAR = "UNCLEAR"


@dataclass(frozen=True)
class FSMDecision:
    accepted: bool
    stale_epoch_rejected: bool
    state_before: FSMState
    state_after: FSMState
    intent: CallerIntent
    requires_llm: bool
    scripted_reply: Optional[str]
    end_call: bool


# ---------------------------------------------------------------------------
# Trilingual HITAM <75% Attendance Script Templates (Telugu, Hindi, English)
# ---------------------------------------------------------------------------
PROMPTS: Dict[SupportedLang, Dict[str, str]] = {
    "te": {
        "GREETING": (
            "నమస్కారం {Parent_Name} గారు, నేను హైదరాబాద్ HITAM కళాశాల నుండి మాట్లాడుతున్నాను. "
            "మీరు {Student_Name} గారి తల్లిదండ్రులేనా?"
        ),
        "ATTENDANCE_NOTICE": (
            "ధన్యవాదాలు అండి. ముఖ్య గమనిక: {Student_Name} గారి ప్రస్తుత హాజరు {Attendance}% మాత్రమే ఉంది, "
            "ఇది కనీస 75% కంటే తక్కువగా ఉంది. దయచేసి ఈ వారం కళాశాలకు వచ్చి మెంటార్‌ని కలవగలరా?"
        ),
        "ACKNOWLEDGE_GOODBYE": (
            "చాలా ధన్యవాదాలు {Parent_Name} గారు. మీ సమాచారాన్ని నమోదు చేశాము, కళాశాలలో కలుద్దాము. నమస్కారం."
        ),
        "CALLBACK_GOODBYE": (
            "సరే అండి {Parent_Name} గారు, మీకు అనుకూలమైన సమయంలో మళ్ళీ కాల్ చేస్తాము. ధన్యవాదాలు, నమస్కారం."
        ),
        "DECLINE_GOODBYE": (
            "క్షమించండి అండి, ఈ నంబర్‌ను వెంటనే అప్‌డేట్ చేస్తాము. మీ సమయానికి ధన్యవాదాలు, నమస్కారం."
        ),
        "UNCLEAR_PROMPT": (
            "క్షమించండి అండి, మీ మాట సరిగ్గా వినిపించలేదు. {Student_Name} గారి హాజరు {Attendance}% ఉంది, "
            "మీరు కళాశాలకు రాగలరా?"
        ),
        "UNCLEAR_MAX_GOODBYE": (
            "సరే అండి, హాజరు వివరాలను SMS ద్వారా కూడా పంపిస్తాము. ధన్యవాదాలు, నమస్కారం."
        ),
    },
    "hi": {
        "GREETING": (
            "नमस्ते {Parent_Name} जी, मैं हैदराबाद के HITAM कॉलेज से बोल रही हूँ। "
            "क्या मेरी बात {Student_Name} के अभिभावक से हो रही है?"
        ),
        "ATTENDANCE_NOTICE": (
            "धन्यवाद जी। एक ज़रूरी सूचना है: {Student_Name} की वर्तमान उपस्थिति केवल {Attendance}% है, "
            "जो अनिवार्य 75% से कम है। कृपया इस सप्ताह कॉलेज आकर विभागाध्यक्ष से मिलें।"
        ),
        "ACKNOWLEDGE_GOODBYE": (
            "बहुत धन्यवाद {Parent_Name} जी। हमने आपकी पुष्टि दर्ज कर ली है। नमस्ते।"
        ),
        "CALLBACK_GOODBYE": (
            "ठीक है {Parent_Name} जी, हम आपको बाद में सुविधाजनक समय पर कॉल करेंगे। धन्यवाद, नमस्ते।"
        ),
        "DECLINE_GOODBYE": (
            "क्षमा कीजिए जी, हम इस नंबर की जानकारी तुरंत अपडेट कर देंगे। आपके समय के लिए धन्यवाद, नमस्ते।"
        ),
        "UNCLEAR_PROMPT": (
            "क्षमा करें जी, आपकी आवाज़ स्पष्ट नहीं आई। {Student_Name} की उपस्थिति {Attendance}% है, "
            "क्या आप इस सप्ताह कॉलेज आ सकेंगे?"
        ),
        "UNCLEAR_MAX_GOODBYE": (
            "कोई बात नहीं जी, हम उपस्थिति का विवरण SMS पर भी भेज देंगे। धन्यवाद, नमस्ते।"
        ),
    },
    "en": {
        "GREETING": (
            "Hello {Parent_Name}, I am calling from HITAM College in Hyderabad. "
            "Am I speaking with the parent or guardian of {Student_Name}?"
        ),
        "ATTENDANCE_NOTICE": (
            "Thank you. Important attendance alert: {Student_Name} currently has {Attendance}% attendance, "
            "which is below the mandatory 75% requirement. Could you please visit the campus this week to meet the mentor?"
        ),
        "ACKNOWLEDGE_GOODBYE": (
            "Thank you very much, {Parent_Name}. We have recorded your confirmation and look forward to meeting you. Goodbye."
        ),
        "CALLBACK_GOODBYE": (
            "Certainly {Parent_Name}, we will call you back at a more convenient time. Thank you and goodbye."
        ),
        "DECLINE_GOODBYE": (
            "Apologies for the inconvenience. We will update our contact records right away. Goodbye."
        ),
        "UNCLEAR_PROMPT": (
            "Sorry, I could not hear you clearly. {Student_Name} has {Attendance}% attendance at HITAM. "
            "Will you be able to visit the campus this week?"
        ),
        "UNCLEAR_MAX_GOODBYE": (
            "We will also share the attendance details by SMS for your convenience. Thank you and goodbye."
        ),
    },
}


# ---------------------------------------------------------------------------
# Multilingual + Tenglish + Hinglish Intent Phrase Patterns
# ---------------------------------------------------------------------------
_DECLINE_PATTERNS = (
    # English
    r"\bwrong number\b",
    r"\bnot the parent\b",
    r"\bdon'?t call\b",
    r"\bdo not call\b",
    r"\bstop calling\b",
    r"\bnot interested\b",
    r"\bno[\s,]+wrong\b",
    # Telugu + Tenglish
    r"రాంగ్ నంబర్",
    r"తప్పు నంబర్",
    r"కాల్ చేయకండి",
    r"వద్దు",
    r"నేను కాదు",
    r"\btappu number\b",
    r"\bcall cheyakandi\b",
    r"\bvaddu\b",
    r"\bnenu kaadu\b",
    r"\bnenu kadu\b",
    # Hindi + Hinglish
    r"गलत नंबर",
    r"रॉन्ग नंबर",
    r"कॉल मत",
    r"फोन मत",
    r"नहीं चाहिए",
    r"मैं नहीं हूँ",
    r"\bgalat number\b",
    r"\bcall mat\b",
    r"\bnahi chahiye\b",
)

_CALLBACK_PATTERNS = (
    # English
    r"\bcall (?:me )?later\b",
    r"\bcall back\b",
    r"\bbusy right now\b",
    r"\bin a meeting\b",
    r"\bdriving\b",
    r"\bcall tomorrow\b",
    r"\bevening\b.*\bcall\b",
    # Telugu + Tenglish
    r"తర్వాత కాల్",
    r"తరువాత కాల్",
    r"మళ్ళీ ఫోన్",
    r"బిజీగా ఉన్నా",
    r"సాయంత్రం కాల్",
    r"\btarvata call\b",
    r"\btaruvatha call\b",
    r"\bbusy ga unna\b",
    r"\bmalli call\b",
    # Hindi + Hinglish
    r"बाद में कॉल",
    r"बाद में फोन",
    r"अभी व्यस्त",
    r"मीटिंग में",
    r"बिजी हूँ",
    r"शाम को कॉल",
    r"\bbaad mein call\b",
    r"\babhi busy\b",
    r"\bshaam ko call\b",
)

_REPEAT_PATTERNS = (
    # English
    r"\brepeat\b",
    r"\bsay (?:that )?again\b",
    r"\bpardon\b",
    r"\bdidn'?t hear\b",
    r"\bcome again\b",
    # Telugu + Tenglish
    r"మళ్ళీ చెప్పండి",
    r"మరొకసారి చెప్పండి",
    r"వినిపించలేదు",
    r"\bmalli cheppandi\b",
    r"\bvinipinchaledu\b",
    r"\binkosari cheppandi\b",
    # Hindi + Hinglish
    r"फिर से बोलिए",
    r"फिर से बताइए",
    r"दोबारा बोलिए",
    r"सुनाई नहीं दिया",
    r"\bphir se boliye\b",
    r"\bdobara boliye\b",
    r"\bsunai nahi\b",
)

_QUESTION_PATTERNS = (
    r"\?",
    # English academic/attendance question cues
    r"\bwhy\b",
    r"\bhow much\b",
    r"\bhow many\b",
    r"\bwhat time\b",
    r"\bwhen should\b",
    r"\bwhom\b",
    r"\bwho should\b",
    r"\bmedical\b",
    r"\bcertificate\b",
    r"\bcondonation\b",
    r"\bdetain",
    r"\bexam",
    r"\bfee",
    r"\bhod\b",
    r"\bmentor\b",
    r"\btiming",
    r"\bsaturday\b",
    # Telugu + Tenglish question cues
    r"ఎంత",
    r"ఎందుకు",
    r"ఎప్పుడు",
    r"ఎవరిని",
    r"ఎక్కడ",
    r"మెడికల్",
    r"పరీక్ష",
    r"టైమింగ్",
    r"\bentha\b",
    r"\benduku\b",
    r"\beppudu\b",
    r"\bevarini\b",
    r"\bekkada\b",
    # Hindi + Hinglish question cues
    r"कितना",
    r"कितनी",
    r"क्यों",
    r"कब",
    r"किससे",
    r"कहाँ",
    r"मेडिकल",
    r"परीक्षा",
    r"\bkitna\b",
    r"\bkitni\b",
    r"\bkyun\b",
    r"\bkyo\b",
    r"\bkab\b",
    r"\bkisse\b",
)

_CONFIRM_OR_ACK_PATTERNS = (
    # English
    r"\byes\b",
    r"\byeah\b",
    r"\bspeaking\b",
    r"\bi am (?:his|her|the) (?:father|mother|parent|guardian)\b",
    r"\bokay\b",
    r"\bok\b",
    r"\bsure\b",
    r"\bnoted\b",
    r"\bi will (?:come|visit|meet|talk)\b",
    r"\bwe will (?:come|visit|meet)\b",
    r"\bthank you\b",
    # Telugu + Tenglish
    r"అవును",
    r"అవునండి",
    r"సరే",
    r"మాట్లాడుతున్నాను",
    r"తండ్రిని",
    r"తల్లిని",
    r"వస్తాను",
    r"వస్తాము",
    r"కలుస్తాను",
    r"చెప్తాను",
    r"\bavunu\b",
    r"\bavunandi\b",
    r"\bsare\b",
    r"\bvastanu\b",
    r"\bvasthanu\b",
    r"\bkalustanu\b",
    # Hindi + Hinglish
    r"हाँ",
    r"जी हाँ",
    r"बोल रहा",
    r"बोल रही",
    r"पिता",
    r"माता",
    r"ठीक है",
    r"आऊंगा",
    r"आऊंगी",
    r"आएंगे",
    r"मिलेंगे",
    r"\bhaan\b",
    r"\bhanji\b",
    r"\btheek hai\b",
    r"\bthik hai\b",
    r"\baaunga\b",
    r"\baayenge\b",
)

_COMPILED_DECLINE = [re.compile(p, re.IGNORECASE) for p in _DECLINE_PATTERNS]
_COMPILED_CALLBACK = [re.compile(p, re.IGNORECASE) for p in _CALLBACK_PATTERNS]
_COMPILED_REPEAT = [re.compile(p, re.IGNORECASE) for p in _REPEAT_PATTERNS]
_COMPILED_QUESTION = [re.compile(p, re.IGNORECASE) for p in _QUESTION_PATTERNS]
_COMPILED_ACK = [re.compile(p, re.IGNORECASE) for p in _CONFIRM_OR_ACK_PATTERNS]


def classify_caller_intent(transcript: str, current_state: FSMState) -> CallerIntent:
    """
    Deterministic multilingual intent classifier (~0.5-2 ms CPU, 0 LLM tokens).
    Priority ordering ensures DECLINE, CALLBACK, REPEAT, and free-form QUESTION
    override simple affirmative words (e.g., "Yes speaking, why is attendance low?").
    """
    norm = normalize_multilingual_text(transcript)
    if not norm or len(norm) < 2:
        return CallerIntent.UNCLEAR

    if any(rx.search(norm) for rx in _COMPILED_DECLINE):
        return CallerIntent.DECLINE
    if any(rx.search(norm) for rx in _COMPILED_CALLBACK):
        return CallerIntent.CALLBACK_REQUEST
    if any(rx.search(norm) for rx in _COMPILED_REPEAT):
        return CallerIntent.REPEAT
    if any(rx.search(norm) for rx in _COMPILED_QUESTION):
        return CallerIntent.QUESTION

    if any(rx.search(norm) for rx in _COMPILED_ACK):
        if current_state == FSMState.GREETING:
            return CallerIntent.CONFIRM_PARENT
        return CallerIntent.ACKNOWLEDGE

    # Multi-word substantive utterance without scripted keywords -> treat as parent question
    if len(norm.split()) >= 4:
        return CallerIntent.QUESTION

    return CallerIntent.UNCLEAR


class AttendanceFSM:
    """
    Thread-safe, epoch-guarded state machine for HITAM <75% attendance calls.
    """

    MAX_UNCLEAR_RETRIES = 2

    def __init__(self, context: AttendanceCallContext, lang: SupportedLang) -> None:
        self.context = context
        self.lang: SupportedLang = lang
        self._state: FSMState = FSMState.GREETING
        self._notice_delivered: bool = False
        self._unclear_count: int = 0
        self._last_applied_epoch: int = -1
        self._last_bot_utterance: str = ""
        self._lock = threading.Lock()

    @property
    def state(self) -> FSMState:
        return self._state

    @property
    def is_terminal(self) -> bool:
        return self._state in (FSMState.DECLINE, FSMState.GOODBYE)

    def _fmt(self, template_key: str, lang: Optional[SupportedLang] = None) -> str:
        active_lang = lang or self.lang
        att_val = (
            int(self.context.attendance_pct)
            if float(self.context.attendance_pct).is_integer()
            else round(float(self.context.attendance_pct), 1)
        )
        txt = PROMPTS[active_lang][template_key].format(
            Parent_Name=self.context.parent_name,
            Student_Name=self.context.student_name,
            Attendance=att_val,
        )
        return txt

    def opening_greeting(self, lang: Optional[SupportedLang] = None) -> str:
        """Returns opening GREETING prompt when call connects."""
        with self._lock:
            if lang is not None:
                self.lang = lang
            self._state = FSMState.GREETING
            self._last_bot_utterance = self._fmt("GREETING")
            return self._last_bot_utterance

    def invalidate_below_epoch(self, new_epoch: int) -> None:
        """
        Called immediately on barge-in (`SPEECH_START`) or hangup so any in-flight
        ASR/LLM work carrying an older `turn_epoch < new_epoch` can never mutate state.
        """
        with self._lock:
            if new_epoch - 1 > self._last_applied_epoch:
                self._last_applied_epoch = new_epoch - 1

    def step(
        self,
        transcript: str,
        turn_epoch: int,
        lang: Optional[SupportedLang] = None,
    ) -> FSMDecision:
        """
        Evaluates caller transcript at `turn_epoch`.
        Rejects stale epochs or post-DECLINE/GOODBYE turns atomically.
        """
        with self._lock:
            state_before = self._state
            if lang is not None:
                self.lang = lang

            # Guard 1: Monotonic epoch check + terminal DECLINE/GOODBYE lock
            if turn_epoch <= self._last_applied_epoch or self._state in (
                FSMState.DECLINE,
                FSMState.GOODBYE,
            ):
                return FSMDecision(
                    accepted=False,
                    stale_epoch_rejected=True,
                    state_before=state_before,
                    state_after=self._state,
                    intent=CallerIntent.UNCLEAR,
                    requires_llm=False,
                    scripted_reply=None,
                    end_call=self._state in (FSMState.DECLINE, FSMState.GOODBYE),
                )

            self._last_applied_epoch = turn_epoch
            intent = classify_caller_intent(transcript, state_before)

            # 1. DECLINE from any state transitions atomically to GOODBYE (terminal)
            if intent == CallerIntent.DECLINE:
                self._state = FSMState.GOODBYE
                reply = self._fmt("DECLINE_GOODBYE")
                self._last_bot_utterance = reply
                return FSMDecision(
                    accepted=True,
                    stale_epoch_rejected=False,
                    state_before=state_before,
                    state_after=FSMState.GOODBYE,
                    intent=CallerIntent.DECLINE,
                    requires_llm=False,
                    scripted_reply=reply,
                    end_call=True,
                )

            # 2. CALLBACK_REQUEST from any state -> polite scheduling goodbye
            if intent == CallerIntent.CALLBACK_REQUEST:
                self._state = FSMState.GOODBYE
                reply = self._fmt("CALLBACK_GOODBYE")
                self._last_bot_utterance = reply
                return FSMDecision(
                    accepted=True,
                    stale_epoch_rejected=False,
                    state_before=state_before,
                    state_after=FSMState.GOODBYE,
                    intent=CallerIntent.CALLBACK_REQUEST,
                    requires_llm=False,
                    scripted_reply=reply,
                    end_call=True,
                )

            # 3. REPEAT -> replay last prompt or attendance notice
            if intent == CallerIntent.REPEAT:
                target_state = (
                    FSMState.WAIT_REPLY if self._notice_delivered else FSMState.GREETING
                )
                self._state = target_state
                reply = self._last_bot_utterance or self._fmt(
                    "ATTENDANCE_NOTICE" if self._notice_delivered else "GREETING"
                )
                return FSMDecision(
                    accepted=True,
                    stale_epoch_rejected=False,
                    state_before=state_before,
                    state_after=target_state,
                    intent=CallerIntent.REPEAT,
                    requires_llm=False,
                    scripted_reply=reply,
                    end_call=False,
                )

            # 4. Parent confirms identity during GREETING -> deliver ATTENDANCE_NOTICE -> WAIT_REPLY
            if state_before == FSMState.GREETING and intent == CallerIntent.CONFIRM_PARENT:
                self._notice_delivered = True
                self._unclear_count = 0
                self._state = FSMState.WAIT_REPLY
                reply = self._fmt("ATTENDANCE_NOTICE")
                self._last_bot_utterance = reply
                return FSMDecision(
                    accepted=True,
                    stale_epoch_rejected=False,
                    state_before=state_before,
                    state_after=FSMState.WAIT_REPLY,
                    intent=CallerIntent.CONFIRM_PARENT,
                    requires_llm=False,
                    scripted_reply=reply,
                    end_call=False,
                )

            # 5. Free-form QUESTION -> route to Local LLM Brain (stay in WAIT_REPLY)
            if intent == CallerIntent.QUESTION:
                self._notice_delivered = True
                self._unclear_count = 0
                self._state = FSMState.WAIT_REPLY
                return FSMDecision(
                    accepted=True,
                    stale_epoch_rejected=False,
                    state_before=state_before,
                    state_after=FSMState.WAIT_REPLY,
                    intent=CallerIntent.QUESTION,
                    requires_llm=True,
                    scripted_reply=None,
                    end_call=False,
                )

            # 6. ACKNOWLEDGE after notice delivered -> GOODBYE
            if intent in (CallerIntent.ACKNOWLEDGE, CallerIntent.CONFIRM_PARENT):
                if not self._notice_delivered:
                    self._notice_delivered = True
                    self._state = FSMState.WAIT_REPLY
                    reply = self._fmt("ATTENDANCE_NOTICE")
                    self._last_bot_utterance = reply
                    return FSMDecision(
                        accepted=True,
                        stale_epoch_rejected=False,
                        state_before=state_before,
                        state_after=FSMState.WAIT_REPLY,
                        intent=CallerIntent.CONFIRM_PARENT,
                        requires_llm=False,
                        scripted_reply=reply,
                        end_call=False,
                    )
                self._state = FSMState.GOODBYE
                reply = self._fmt("ACKNOWLEDGE_GOODBYE")
                self._last_bot_utterance = reply
                return FSMDecision(
                    accepted=True,
                    stale_epoch_rejected=False,
                    state_before=state_before,
                    state_after=FSMState.GOODBYE,
                    intent=CallerIntent.ACKNOWLEDGE,
                    requires_llm=False,
                    scripted_reply=reply,
                    end_call=True,
                )

            # 7. UNCLEAR -> retry up to MAX_UNCLEAR_RETRIES, then graceful SMS fallback goodbye
            self._unclear_count += 1
            if self._unclear_count > self.MAX_UNCLEAR_RETRIES:
                self._state = FSMState.GOODBYE
                reply = self._fmt("UNCLEAR_MAX_GOODBYE")
                self._last_bot_utterance = reply
                return FSMDecision(
                    accepted=True,
                    stale_epoch_rejected=False,
                    state_before=state_before,
                    state_after=FSMState.GOODBYE,
                    intent=CallerIntent.UNCLEAR,
                    requires_llm=False,
                    scripted_reply=reply,
                    end_call=True,
                )

            self._notice_delivered = True
            self._state = FSMState.WAIT_REPLY
            reply = self._fmt("UNCLEAR_PROMPT")
            self._last_bot_utterance = reply
            return FSMDecision(
                accepted=True,
                stale_epoch_rejected=False,
                state_before=state_before,
                state_after=FSMState.WAIT_REPLY,
                intent=CallerIntent.UNCLEAR,
                requires_llm=False,
                scripted_reply=reply,
                end_call=False,
            )

    def classify_call_outcome(self, duration_sec: float) -> str:
        """Ported from `voice_broadcast_demo/main.py` (<12s hangup heuristic)."""
        if duration_sec < EARLY_HANGUP_THRESHOLD_SEC and self._state != FSMState.GOODBYE:
            return "Answered but not listened to the call"
        if self._notice_delivered:
            return "Informed"
        return f"Ended in state {self._state.value}"
