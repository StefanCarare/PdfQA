"""Jurnalizarea: logger, istoric de live_log si accesul la el.

Ultimele 100 de mesaje pastrate in memorie, ca interfata sa le poata afisa
fara a rescrie fisierele de log.
"""
import logging
import os
import threading
from collections import deque
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Jurnal pe disc, in plus fata de consola. Necesar pentru diagnostic: evenimentele
# arborelui se declanseaza doar la interactiune reala in browser, iar consola
# nu mai este vizibila dupa ce fereastra se inchide.
_LOG_FILE = os.path.join(
    os.environ.get("PDFQA_LOG_DIR")
    or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "data", "logs"),
    "pdfqa.log")
try:
    os.makedirs(os.path.dirname(os.path.abspath(_LOG_FILE)), exist_ok=True)
    _handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
    _handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(_handler)
    logger.info("[LOG] Jurnal deschis la %s", os.path.abspath(_LOG_FILE))
except Exception as _exc:  # jurnalizarea nu trebuie sa opreasca aplicatia
    print(f"[LOG] Nu s-a putut deschide jurnalul: {_exc}")


live_log_history = deque(maxlen=100)

log_lock = threading.Lock()


# ----------------------------------------------------------------------
# live_log
# ----------------------------------------------------------------------

def live_log(message):
    """Funcție pentru logging live cu istoric."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    log_message = f"[{timestamp}] {message}"
    
    with log_lock:
        live_log_history.append(log_message)
        # Scrie și în logul normal
        logger.info(message)
    
    return log_message


# ----------------------------------------------------------------------
# get_all_live_logs
# ----------------------------------------------------------------------

def get_all_live_logs():
    """Obține toate logurile live pentru afișare."""
    with log_lock:
        return "\n".join(list(live_log_history)) if live_log_history else "⏳ Aștept procesare..."


# ----------------------------------------------------------------------
# clear_live_logs
# ----------------------------------------------------------------------

def clear_live_logs():
    """Curăță logurile live."""
    with log_lock:
        live_log_history.clear()
