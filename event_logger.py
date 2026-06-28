"""
event_logger.py — Event Logging & Alert Notification System
=============================================================

Part of the Smart Surveillance System (CSCI435 Project)
Member: Vritti

This module handles:
  1. Logging all surveillance events to Supabase with timestamps
  2. Real-time alert notifications (pop-ups + sound) via Streamlit
  3. Activity timeline display
  4. Searchable event history

Supabase Table Required:
    Table name: events
    Columns:
        - id: int8 (primary key, auto increment)
        - event_type: text (e.g. "face_detected", "unknown_person", "weapon_detected")
        - person_name: text (nullable)
        - camera: text
        - confidence: float4 (nullable)
        - timestamp: timestamptz (default now())
        - is_flagged: bool (default false)

Usage:
    from event_logger import EventLogger
    logger = EventLogger(supabase_url, supabase_key)
    logger.log_event("face_detected", person_name="John", camera="Camera 1", confidence=0.95)
"""

import time
import base64
from datetime import datetime
from typing import Optional, List, Dict
from supabase import create_client

# Supabase credentials — update these

SUPABASE_URL = "https://xqaxtgwtvbitbfktbvdc.supabase.co"
SUPABASE_KEY = "sb_anon_eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InhxYXh0Z3d0dmJpdGJma3RidmRjIiwicm9sZSI6ImFub24iLCJpYXQiOjE3Nzk3MTkyOTYsImV4cCI6MjA5NTI5NTI5Nn0.3Y4kXp-oDr4M4pS8MQkRxKSLmOypI3IX4AL-bGEZlAc"



# Event types

EVENT_TYPES = {
    "face_detected"    : "🟢 Face Recognised",
    "unknown_person"   : "🔴 Unknown Person Detected",
    "weapon_detected"  : "🚨 Weapon Detected",
    "suspicious_pose"  : "⚠️ Suspicious Pose Detected",
    "motion_detected"  : "〽️ Motion Detected",
    "system_start"     : "✅ System Started",
    "system_stop"      : "⏹ System Stopped",
}


# Sound alert

ALERT_SOUND_HTML = """
<audio autoplay>
  <source src="https://www.soundjay.com/buttons/sounds/beep-07.mp3" type="audio/mpeg">
</audio>
"""

CRITICAL_SOUND_HTML = """
<audio autoplay>
  <source src="https://www.soundjay.com/misc/sounds/bell-ringing-05.mp3" type="audio/mpeg">
</audio>
"""


class EventLogger:
    """Handles event logging to Supabase and real-time alert notifications.

    Args:
        supabase_url: Supabase project URL.
        supabase_key: Supabase anon public key.
    """

    def __init__(self, supabase_url: str = SUPABASE_URL, supabase_key: str = SUPABASE_KEY):
        try:
            self.client = create_client(supabase_url, supabase_key)
            self.connected = True
            print("[INFO] EventLogger connected to Supabase.")
        except Exception as e:
            self.client = None
            self.connected = False
            print(f"[WARN] EventLogger could not connect to Supabase: {e}")

        # In-memory log for current session (used if Supabase is offline)
        self._session_log: List[Dict] = []

    def log_event(
        self,
        event_type: str,
        person_name: Optional[str] = None,
        camera: str = "Camera 1 - Main Entrance",
        confidence: Optional[float] = None,
        is_flagged: bool = False,
    ) -> Dict:
        """Log a surveillance event to Supabase and session memory.

        Args:
            event_type: One of the EVENT_TYPES keys.
            person_name: Name of recognised person (nullable).
            camera: Camera source label.
            confidence: Detection confidence score (nullable).
            is_flagged: True if this is a high priority event.

        Returns:
            The event record dict.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        record = {
            "event_type" : event_type,
            "person_name": person_name,
            "camera"     : camera,
            "confidence" : round(confidence, 3) if confidence else None,
            "is_flagged" : is_flagged,
            "timestamp"  : timestamp,
        }

        # Save to session memory
        self._session_log.append(record)

        # Save to Supabase
        if self.connected and self.client:
            try:
                self.client.table("events").insert(record).execute()
            except Exception as e:
                print(f"[WARN] Could not save event to Supabase: {e}")

        return record

    def get_session_events(self) -> List[Dict]:
        """Return all events logged in the current session."""
        return self._session_log

    def get_recent_events(self, limit: int = 50) -> List[Dict]:
        """Fetch recent events from Supabase.

        Args:
            limit: Maximum number of events to return.

        Returns:
            List of event dicts ordered by timestamp descending.
        """
        if not self.connected or not self.client:
            return self._session_log[-limit:]

        try:
            response = (
                self.client.table("events")
                .select("*")
                .order("timestamp", desc=True)
                .limit(limit)
                .execute()
            )
            return response.data
        except Exception as e:
            print(f"[WARN] Could not fetch events from Supabase: {e}")
            return self._session_log[-limit:]

    def search_events(
        self,
        event_type: Optional[str] = None,
        person_name: Optional[str] = None,
        flagged_only: bool = False,
    ) -> List[Dict]:
        """Search events by type, person, or flag status.

        Args:
            event_type: Filter by event type.
            person_name: Filter by person name.
            flagged_only: If True only return flagged events.

        Returns:
            Filtered list of events.
        """
        if not self.connected or not self.client:
            results = self._session_log
            if event_type:
                results = [e for e in results if e["event_type"] == event_type]
            if person_name:
                results = [e for e in results if e.get("person_name") == person_name]
            if flagged_only:
                results = [e for e in results if e.get("is_flagged")]
            return results

        try:
            query = self.client.table("events").select("*")
            if event_type:
                query = query.eq("event_type", event_type)
            if person_name:
                query = query.eq("person_name", person_name)
            if flagged_only:
                query = query.eq("is_flagged", True)
            response = query.order("timestamp", desc=True).execute()
            return response.data
        except Exception as e:
            print(f"[WARN] Search failed: {e}")
            return []

    def clear_session(self):
        """Clear in-memory session log."""
        self._session_log = []

# Streamlit UI helpers

def show_alert(event_type: str, message: str, play_sound: bool = True):
    """Show a Streamlit alert notification with optional sound.

    Args:
        event_type: Type of event for styling.
        message: Alert message to display.
        play_sound: Whether to play an audio alert.
    """
    import streamlit as st

    # Critical events — red error box + loud sound
    critical_events = ["weapon_detected", "unknown_person", "suspicious_pose"]

    if event_type in critical_events:
        st.error(f"🚨 {message}")
        if play_sound:
            st.markdown(CRITICAL_SOUND_HTML, unsafe_allow_html=True)
    else:
        st.warning(f"⚠️ {message}")
        if play_sound:
            st.markdown(ALERT_SOUND_HTML, unsafe_allow_html=True)


def show_activity_timeline(events: List[Dict]):
    """Display a formatted activity timeline in Streamlit.

    Args:
        events: List of event dicts from EventLogger.
    """
    import streamlit as st

    if not events:
        st.info("No events logged yet.")
        return

    for event in events:
        event_type  = event.get("event_type", "unknown")
        person      = event.get("person_name", "Unknown")
        camera      = event.get("camera", "Unknown Camera")
        timestamp   = event.get("timestamp", "")
        confidence  = event.get("confidence")
        is_flagged  = event.get("is_flagged", False)

        label = EVENT_TYPES.get(event_type, event_type)
        conf_text = f" ({round(confidence * 100)}% confidence)" if confidence else ""

        if event_type == "face_detected":
            msg = f"{label} — {person}{conf_text} at {camera}"
        elif event_type == "unknown_person":
            msg = f"{label} at {camera}{conf_text}"
        elif event_type == "weapon_detected":
            msg = f"{label} at {camera}{conf_text}"
        elif event_type == "suspicious_pose":
            msg = f"{label} at {camera}"
        else:
            msg = f"{label} at {camera}"

        # Format timestamp nicely
        try:
            dt = datetime.strptime(timestamp[:19], "%Y-%m-%d %H:%M:%S")
            time_str = dt.strftime("%I:%M %p")
        except:
            time_str = timestamp

        col1, col2 = __import__('streamlit').columns([3, 1])
        with col1:
            if is_flagged:
                st.error(f"🚩 {msg}")
            elif event_type in ["weapon_detected", "unknown_person", "suspicious_pose"]:
                st.warning(msg)
            else:
                st.success(msg)
        with col2:
            st.caption(time_str)


def show_search_bar(logger: EventLogger):
    """Display a search interface for event history in Streamlit.

    Args:
        logger: EventLogger instance.
    """
    import streamlit as st

    st.markdown("### 🔍 Search Event History")

    col1, col2, col3 = st.columns(3)

    with col1:
        selected_type = st.selectbox(
            "Event Type",
            ["All"] + list(EVENT_TYPES.keys())
        )

    with col2:
        person_search = st.text_input("Person Name", placeholder="e.g. John Doe")

    with col3:
        flagged_only = st.checkbox("Flagged Only")

    if st.button("🔎 Search"):
        results = logger.search_events(
            event_type=None if selected_type == "All" else selected_type,
            person_name=person_search if person_search else None,
            flagged_only=flagged_only,
        )
        st.markdown(f"**{len(results)} result(s) found:**")
        show_activity_timeline(results)


if __name__ == "__main__":
    # Quick test — logs a few events and prints them
    logger = EventLogger()

    logger.log_event("system_start", camera="Camera 1 - Main Entrance")
    logger.log_event("face_detected", person_name="John Doe", camera="Camera 1 - Main Entrance", confidence=0.92)
    logger.log_event("unknown_person", camera="Camera 2 - Parking Area", confidence=0.78, is_flagged=True)
    logger.log_event("weapon_detected", camera="Camera 3 - Hallway", confidence=0.88, is_flagged=True)

    print("\n--- Session Log ---")
    for event in logger.get_session_events():
        print(event)
