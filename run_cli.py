"""Inference script: ask a Turkish/English question, get evet/hayır/bilmiyorum.

Supports conversation memory: the model remembers recent Q&A pairs during the
session. Use /reset to clear memory, /help to list commands.
"""

import os
import sys
import warnings
import argparse

from prompt_toolkit import prompt
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.styles import Style

# Enable ANSI colors on Windows (Virtual Terminal processing)
if os.name == "nt":
    os.system("")

# ANSI color codes
COLOR_RESET = "\033[0m"
COLOR_BOLD = "\033[1m"
COLOR_CYAN = "\033[36m"      # question
COLOR_GREEN = "\033[32m"     # evet/yes
COLOR_RED = "\033[31m"       # hayır/no
COLOR_YELLOW = "\033[33m"    # warnings
COLOR_ORANGE = "\033[38;5;208m"  # bilmiyorum/unsure (orange)
COLOR_GRAY = "\033[90m"      # meta info
COLOR_MAGENTA = "\033[38;5;208m"  # commands/settings (orange)
COLOR_BLUE = "\033[34m"      # table border / labels
COLOR_BRIGHT_WHITE = "\033[97m"

ANSWER_COLORS = {
    0: COLOR_GREEN,   # evet/yes
    1: COLOR_RED,     # hayır/no
    2: COLOR_ORANGE,  # bilmiyorum/unsure (orange)
}

# prompt_toolkit style for the input line (same palette as printed output)
PROMPT_STYLE = Style.from_dict({
    "prompt-label": "bold #5fd7ff",    # cyan
    "prompt-command": "bold #ff87d7",  # orange
    "prompt-input": "#ffffff",
    "completion-menu.completion": "bg:#222222 #ffffff",
    "completion-menu.completion.current": "bg:#005f5f #ffffff bold",
})


def _colored(text: str, color: str, bold: bool = False) -> str:
    """Wrap text with ANSI color and reset codes."""
    return f"{COLOR_BOLD if bold else ''}{color}{text}{COLOR_RESET}"


def _value_color(value: object) -> str:
    """Colorize boolean / numeric setting values consistently."""
    if isinstance(value, bool):
        return COLOR_GREEN if value else COLOR_RED
    if isinstance(value, (int, float)):
        return COLOR_CYAN
    return COLOR_BRIGHT_WHITE

# Arithmetic statements are handled by model.math_solver.solve_math_text, which is
# the single source of truth for the CLI and the web UI. A local duplicate here
# previously drifted out of sync with it, so it has been removed.


class CommandCompleter(Completer):
    """Tab completer for /commands and /settings sub-options."""

    COMMANDS = ["/reset", "/help", "/memory", "/settings", "/set",
                "/status", "/copy"]
    SETTINGS_OPTS = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
    SETTINGS_VAL_1 = ["true", "false", "1", "0", "yes", "no", "evet", "hayır", "on", "off"]
    SETTINGS_VAL_BOOL = SETTINGS_VAL_1
    SETTINGS_VAL_4 = ["tr", "en", "turkish", "english", "türkçe", "ingilizce"]
    SETTINGS_VAL_5 = ["auto", "cpu", "cuda", "gpu"]
    SETTINGS_VAL_6 = SETTINGS_VAL_BOOL
    SETTINGS_VAL_7 = SETTINGS_VAL_BOOL
    SETTINGS_VAL_8 = SETTINGS_VAL_BOOL
    COPY_VALS = ["answer", "cevap", "question", "soru", "both", "ikisi"]
    EXIT_CMDS = ["q", "quit", "çıkış", "exit"]

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/"):
            return

        parts = text.split()
        if len(parts) == 1:
            # Completing the command itself
            prefix = parts[0]
            for cmd in self.COMMANDS:
                if cmd.startswith(prefix):
                    yield Completion(cmd, start_position=-len(prefix))
        elif parts[0] in ("/settings", "/set") and len(parts) == 2:
            # Completing setting number
            prefix = parts[1]
            for opt in self.SETTINGS_OPTS:
                if opt.startswith(prefix):
                    yield Completion(opt, start_position=-len(prefix))
        elif parts[0] in ("/settings", "/set") and len(parts) == 3:
            # Completing setting value
            try:
                idx = int(parts[1])
                values = None
                if idx in (5, 6, 7, 8, 9):
                    values = self.SETTINGS_VAL_BOOL
                elif idx == 3:
                    values = self.SETTINGS_VAL_4
                elif idx == 4:
                    values = self.SETTINGS_VAL_5
                if values is not None:
                    prefix = parts[2]
                    for val in values:
                        if val.startswith(prefix.lower()):
                            yield Completion(val, start_position=-len(prefix))
            except ValueError:
                pass
        elif parts[0] == "/copy" and len(parts) == 2:
            prefix = parts[1]
            for val in self.COPY_VALS:
                if val.startswith(prefix.lower()):
                    yield Completion(val, start_position=-len(prefix))


# Suppress PyTorch nested-tensor prototype warning (harmless, not an error)
warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.clipboard import copy_to_clipboard  # noqa: E402
from core.context import ConversationContext  # noqa: E402
from core.memory_store import load_entries, save_entries  # noqa: E402
from core.pipeline import Predictor, should_show_web_results  # noqa: E402
from core.responses import get_varied_response  # noqa: E402
from core.settings import (default_settings, load_settings as load_settings_file,  # noqa: E402
                           save_settings as save_settings_file)
from core.web_research import pick_web_answer, web_research  # noqa: E402
from model.calibration import default_min_confidence  # noqa: E402
from model.small_lm import load_model, resolve_device  # noqa: E402
from model.versioning import read_version  # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "runs", "small_lm")

SETTINGS_FILE = os.path.join(MODEL_DIR, "settings.json")
HISTORY_FILE = os.path.join(MODEL_DIR, "history.txt")
MEMORY_FILE = os.path.join(MODEL_DIR, "memory.json")

CLI_DEFAULTS = default_settings(
    min_confidence=default_min_confidence(MODEL_DIR))


def load_settings() -> dict:
    """Load settings from disk, or return defaults."""
    return load_settings_file(SETTINGS_FILE, CLI_DEFAULTS)


def save_settings(settings: dict):
    """Persist settings to disk."""
    save_settings_file(SETTINGS_FILE, settings)


def t(settings: dict, tr_text: str, en_text: str) -> str:
    """Translate helper based on current language setting."""
    return tr_text if settings.get("language", "tr") == "tr" else en_text


def lang_display(settings: dict) -> str:
    """Return both languages side by side, the active one first."""
    lang = settings.get("language", "tr")
    return "tr / en" if lang == "tr" else "en / tr"


def _bool_value(text: str):
    """Parse a true/false setting value; returns None when invalid."""
    val = text.lower()
    if val in ("true", "1", "yes", "evet", "on"):
        return True
    if val in ("false", "0", "no", "hayır", "off"):
        return False
    return None


def _setting_saved(label: str, value: object) -> None:
    """Print a confirmed setting change with consistent colors."""
    print(f"{_colored(label, COLOR_MAGENTA)}: {_colored(str(value), _value_color(value))}")


def _setting_error(settings: dict, tr_text: str, en_text: str) -> None:
    """Print a settings validation error in warning yellow."""
    print(_colored(t(settings, tr_text, en_text), COLOR_YELLOW))


def _copy_message(settings: dict, ok: bool) -> str:
    if ok:
        return t(settings, "Panoya kopyalandı.", "Copied to clipboard.")
    return t(settings, "Pano kullanılamıyor veya kopyalanacak metin yok.",
             "Clipboard unavailable or nothing to copy.")


def _show_web_research(query: str, settings: dict, result: dict = None):
    """Print web results; only called for unsure predictions.

    Result details (title, snippet and URL) are shown in full so the user
    can see the open web answer details.
    """
    results = web_research(query)
    if not results:
        print(f"{COLOR_GRAY}{t(settings, 'Web araştırma sonucu bulunamadı.', 'No web research results found.')}{COLOR_RESET}\n")
        return results, ""
    answer = pick_web_answer(results, query)
    if answer:
        print(f"{COLOR_MAGENTA}{t(settings, 'Web cevabı', 'Web answer')}: {COLOR_RESET}{COLOR_BOLD}{answer}{COLOR_RESET}")
    print(f"{COLOR_MAGENTA}{t(settings, 'Web araştırma / Web research:', 'Web araştırma / Web research:')}{COLOR_RESET}")
    for i, item in enumerate(results, 1):
        print(f"  {COLOR_CYAN}{i}.{COLOR_RESET} {item['title']}")
        if item.get("snippet"):
            print(f"     {COLOR_GRAY}{item['snippet']}{COLOR_RESET}")
        if item.get("url"):
            print(f"     {COLOR_GRAY}{item['url']}{COLOR_RESET}")
    print()
    return results, answer


EXAMPLE_QUESTIONS = [
    ("Hava güzel mi?", 0),
    ("Kapı açık mı?", 0),
    ("2-3 = -2 midir?", 1),
    ("Telefonun yok mu?", 1),
    ("Hava nasıl?", 2),
    ("Ne yapıyorsun?", 2),
    ("Is 2+3 = 5?", 0),
    ("Is 2+2 = 5?", 1),
    ("What is the meaning of life?", 2),
    ("2+2 = 4 midir?", 0),
    ("2x + 3 = 7", 2),
    ("x^2 - 5x + 6 = 0", 2),
    ("3/4 + 1/2 kaç? (5/4)", 2),
    ("150'nin yüzde 20'si? (30)", 2),
    ("2 km kaç metre? (2000)", 2),
    ("yarıçapı 5 dairenin (≈78.54) alanı?", 2),
    ("12 volt 4 ohm akım? (3 A)", 2),
    ("What is 20 percent of 150? (30)", 2),
]

# Keep the CLI onboarding aligned with the capability cards shown on the web
# home screen. The third item is a runnable example question.
CAPABILITY_EXAMPLES = [
    ("Mantık ve karar", "Soruyu evet, hayır veya belirsiz olarak değerlendirir.",
     "Yağmur yağıyorsa piknik yapılır mı?"),
    ("Matematik", "Denklem, yüzde ve temel hesaplamaları çözer.", "2x + 3 = 7"),
    ("Karşılaştırma", "İki durumu verilen bilgilere göre karşılaştırır.",
     "Hangisi daha hızlı: tren mi, bisiklet mi?"),
    ("Dil ve metin", "Kısa metinleri analiz eder, kelime veya harfleri bulur.",
     "Bu cümlede kaç kelime var?"),
]
EXAMPLE_LABELS = ("evet/yes", "hayır/no", "bilmiyorum/unsure")


def _print_startup_table(settings: dict, device: str):
    """Print a compact bordered table with the startup info."""
    version = read_version(MODEL_DIR).get("version", "")
    rows = [
        (t(settings, "Uygulama / App", "Uygulama / App"), "birdil"),
        (t(settings, "Cihaz / Device", "Cihaz / Device"), str(device)),
        (t(settings, "Sürüm / Version", "Sürüm / Version"), version or "-"),
        (t(settings, "Çıkış", "Çıkış"),
         t(settings, "q veya quit yazın.", "Type 'q' or 'quit' to exit.")),
        (t(settings, "Komutlar", "Komutlar"),
         " ".join(CommandCompleter.COMMANDS)),
    ]
    label_w = max(len(label) for label, _ in rows)
    value_w = max(len(value) for _, value in rows)
    width = label_w + value_w + 7
    border = _colored("─" * width, COLOR_BLUE)
    print(f"{COLOR_BLUE}┌{border}{COLOR_BLUE}┐{COLOR_RESET}")
    for label, value in rows:
        label_text = _colored(f"{label:<{label_w}}", COLOR_MAGENTA)
        value_text = _colored(f"{value:<{value_w}}", COLOR_BRIGHT_WHITE)
        print(f"{COLOR_BLUE}│{COLOR_RESET} {label_text} {COLOR_BLUE}:{COLOR_RESET} {value_text}   {COLOR_BLUE}│{COLOR_RESET}")
    print(f"{COLOR_BLUE}└{border}{COLOR_BLUE}┘{COLOR_RESET}")


def main():
    if not os.path.isdir(MODEL_DIR):
        print(_colored(f"Model not found at {MODEL_DIR}. Run train.py first.", COLOR_RED))
        return

    parser = argparse.ArgumentParser(description="birdil etkileşimli sınıflandırıcı")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "gpu"), default=None,
                        help="Çıkarım cihazı; ayarı geçersiz kılar")
    args = parser.parse_args()

    # Load persisted settings
    settings = load_settings()
    requested_device = args.device or settings.get("device", "auto")
    if requested_device == "gpu":
        requested_device = "cuda"
    try:
        device = resolve_device(requested_device)
    except (ValueError, RuntimeError) as exc:
        print(_colored(f"Cihaz ayarı kullanılamadı / Device setting unavailable: {exc}", COLOR_YELLOW))
        device = resolve_device("cpu")
    model, tokenizer, label_names = load_model(MODEL_DIR, device=str(device))

    # Conversation memory and pending math state shared with the web UI
    context = ConversationContext(max_memory=settings.get("max_memory", 10))
    if settings.get("persistent_memory"):
        context.restore(load_entries(MEMORY_FILE, "cli"))
    predictor = Predictor(model, tokenizer, device, label_names, context=context)

    # Last prediction kept for /copy and auto-copy.
    last_question = ""
    last_answer = ""

    _print_startup_table(settings, device)
    print(f"{COLOR_GRAY}{t(settings, 'Bilgiler hatalı olabilir; yanıtlar yalnızca tahmin amaçlıdır.', 'Information may be incorrect; answers are for estimation only.')}{COLOR_RESET}\n")

    while True:
        try:
            prompt_label = t(settings, "Soru / Question: ", "Question / Soru: ")
            try:
                text = prompt(
                    HTML(f"<prompt-label>{prompt_label}</prompt-label>"),
                    completer=CommandCompleter(),
                    history=FileHistory(HISTORY_FILE),
                    style=PROMPT_STYLE,
                ).strip()
            except Exception:
                # Fallback for environments without a real console (e.g. piped input)
                text = input(f"{COLOR_CYAN}{COLOR_BOLD}{prompt_label}{COLOR_RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{COLOR_MAGENTA}{t(settings, 'Görüşmek üzere! Bye!', 'Goodbye! Bye!')}{COLOR_RESET}")
            break

        cmd = text.lower()
        if cmd in ("q", "quit", "çıkış", "exit"):
            print(_colored(t(settings, "Görüşmek üzere! Bye!", "Goodbye! Bye!"), COLOR_MAGENTA))
            break
        if not text:
            continue
        if cmd in ("/reset",):
            context.clear()
            if settings.get("persistent_memory"):
                save_entries(MEMORY_FILE, "cli", [])
            print(f"{COLOR_GREEN}{t(settings, 'Hafıza temizlendi.', 'Memory cleared.')}{COLOR_RESET}")
            continue
        if cmd in ("/help",):
            print(f"{COLOR_MAGENTA}{t(settings, 'Komutlar / Commands:', 'Komutlar / Commands:')}{COLOR_RESET}")
            print(f"  {COLOR_BOLD}/reset{COLOR_RESET}    - {t(settings, 'Hafızayı temizle', 'Clear memory')}")
            print(f"  {COLOR_BOLD}/help{COLOR_RESET}     - {t(settings, 'Bu yardım menüsünü göster', 'Show this help')}")
            print(f"  {COLOR_BOLD}/memory{COLOR_RESET}   - {t(settings, 'Son konuşmaları göster', 'Show recent memory')}")
            print(f"  {COLOR_BOLD}/settings{COLOR_RESET} - {t(settings, 'Ayarları göster ve değiştir', 'Show and change settings')} ({COLOR_BOLD}/set{COLOR_RESET})")
            print(f"  {COLOR_BOLD}/copy{COLOR_RESET}     - {t(settings, 'Panoya kopyala: /copy answer|question|both', 'Copy to clipboard: /copy answer|question|both')}")
            print(f"  {COLOR_BOLD}/status{COLOR_RESET}   - {t(settings, 'Model ve cihaz durumu', 'Model and device status')}")
            print(f"{COLOR_MAGENTA}{t(settings, 'Örnek sorular / Example questions:', 'Örnek sorular / Example questions:')}{COLOR_RESET}")
            for ex in EXAMPLE_QUESTIONS:
                print(f"  {COLOR_CYAN}-{COLOR_RESET} {ex}")
            print(f"{COLOR_MAGENTA}{t(settings, 'AI ile neler yapabilirsin?', 'What can AI help you think through?')}{COLOR_RESET}")
            for title, description, question in CAPABILITY_EXAMPLES:
                print(f"  {COLOR_BOLD}{title}{COLOR_RESET}: {description}  {COLOR_GRAY}[{question}]{COLOR_RESET}")
            continue
        if cmd in ("/status",):
            version = read_version(MODEL_DIR).get("version", "")
            print(_colored("birdil status:", COLOR_MAGENTA, bold=True))
            parts = [
                f"{_colored(t(settings, 'Cihaz', 'Device'), COLOR_MAGENTA)}: {_colored(str(device), COLOR_CYAN)}",
                f"{_colored(t(settings, 'Sürüm', 'Version'), COLOR_MAGENTA)}: {_colored(version or '-', COLOR_BRIGHT_WHITE)}",
                f"{_colored(t(settings, 'Hafıza', 'Memory'), COLOR_MAGENTA)}: {_colored(f'{context.memory_size}/{context.memory_limit}', COLOR_CYAN)}",
                f"{_colored('Max len', COLOR_MAGENTA)}: {_colored(str(tokenizer.max_len), COLOR_CYAN)}",
            ]
            print("  " + f"  {COLOR_BLUE}|{COLOR_RESET}  ".join(parts))
            continue

        if cmd in ("/memory",):
            if not context.memory:
                print(f"{COLOR_YELLOW}{t(settings, 'Hafıza boş.', 'Memory is empty.')}{COLOR_RESET}")
            else:
                for i, entry in enumerate(context.memory, 1):
                    q, a, c = entry["question"], entry["label"], entry["confidence"]
                    # Map answer label back to color index
                    label_color_idx = {"evet/yes": 0, "hayır/no": 1, "bilmiyorum/unsure": 2}.get(a, 0)
                    ac = ANSWER_COLORS.get(label_color_idx, COLOR_RESET)
                    varied = get_varied_response(label_color_idx, q)
                    print(f"  {COLOR_CYAN}{i}.{COLOR_RESET} {q}  ->  {ac}{varied}{COLOR_RESET}  [{_colored(a, ac)}  {COLOR_CYAN}{c:.2f}{COLOR_RESET}]")
            continue
        if cmd in ("/settings", "/set"):
            print(_colored(t(settings, 'Ayarlar / Settings:', 'Ayarlar / Settings:'), COLOR_MAGENTA, bold=True))
            items = [
                ("1", t(settings, 'Minimum güven', 'Min confidence'), settings['min_confidence']),
                ("2", t(settings, 'Hafıza boyutu', 'Memory size'), settings['max_memory']),
                ("3", t(settings, 'Language', 'Language / Dil'), lang_display(settings)),
                ("4", t(settings, 'Cihaz', 'Device'), settings.get('device', 'auto')),
                ("5", t(settings, 'AI tahminini zorla', 'Force AI prediction'), settings.get('force_prediction', False)),
                ("6", t(settings, 'Web araştırma', 'Web research'), settings.get('web_research', False)),
                ("7", t(settings, 'Otomatik kopyala', 'Auto-copy'), settings.get('auto_copy', False)),
                ("8", t(settings, 'Kalıcı hafıza', 'Persistent memory'), settings.get('persistent_memory', False)),
                ("9", t(settings, 'Kalıcı hafıza (alias)', 'Persistent memory (alias)'), settings.get('persistent_memory', False)),
            ]
            for num, label, value in items:
                print(f"  {_colored(num + '.', COLOR_CYAN, bold=True)} {label}: {_colored(str(value), _value_color(value))}")
            print(f"  {_colored(t(settings, 'Sürüm', 'Version'), COLOR_CYAN, bold=True)}: {_colored(read_version(MODEL_DIR).get('version', '') or '-', COLOR_BRIGHT_WHITE)}")
            print(f"{COLOR_GRAY}{t(settings, '/settings <no> <değer>  (örn: /settings 1 0.5)', '/settings <no> <value>  (e.g. /settings 1 0.5)')}{COLOR_RESET}")
            continue

        # /copy [answer|cevap|question|soru|both|ikisi]
        parts = text.split()
        if parts[0].lower() == "/copy":
            which = parts[1].lower() if len(parts) > 1 else "answer"
            if which in ("answer", "cevap"):
                payload = last_answer
            elif which in ("question", "soru"):
                payload = last_question
            elif which in ("both", "ikisi"):
                payload = (f"{t(settings, 'Soru', 'Question')}: {last_question}\n"
                           f"{t(settings, 'Cevap', 'Answer')}: {last_answer}")
            else:
                print(f"{COLOR_MAGENTA}{t(settings, 'Kullanım: /copy answer|question|both', 'Usage: /copy answer|question|both')}{COLOR_RESET}")
                continue
            if copy_to_clipboard(payload):
                print(f"{COLOR_GREEN}{_copy_message(settings, True)}{COLOR_RESET}")
            else:
                print(f"{COLOR_YELLOW}{_copy_message(settings, False)}{COLOR_RESET}")
            continue

        # /settings <no> <value>
        parts = text.split()
        if parts[0].lower() in ("/settings", "/set") and len(parts) == 3:
            try:
                idx = int(parts[1])
                if idx == 1:
                    val = float(parts[2])
                    if not 0 <= val <= 1:
                        _setting_error(settings, 'Güven 0 ile 1 arasında olmalı.', 'Confidence must be between 0 and 1.')
                    else:
                        settings["min_confidence"] = val
                        save_settings(settings)
                        _setting_saved(t(settings, 'Minimum güven', 'Min confidence'), val)
                elif idx == 2:
                    val = int(parts[2])
                    if val < 1:
                        _setting_error(settings, 'Hafıza boyutu en az 1 olmalı.', 'Memory size must be at least 1.')
                    else:
                        settings["max_memory"] = val
                        context.resize(val)
                        save_settings(settings)
                        _setting_saved(t(settings, 'Hafıza boyutu', 'Memory size'), val)
                elif idx == 3:
                    val = parts[2].lower()
                    if val in ("tr", "en", "turkish", "english", "ingilizce", "türkçe"):
                        norm = "tr" if val in ("tr", "turkish", "türkçe") else "en"
                        settings["language"] = norm
                        save_settings(settings)
                        _setting_saved(t(settings, 'Language', 'Language / Dil'), lang_display(settings))
                    else:
                        _setting_error(settings, 'Geçersiz dil. Kullan: tr veya en', 'Invalid language. Use tr or en')
                elif idx == 4:
                    val = parts[2].lower()
                    if val not in ("auto", "cpu", "cuda", "gpu"):
                        _setting_error(settings, 'Cihaz auto, cpu, gpu veya cuda olmalı.', 'Device must be auto, cpu, gpu or cuda.')
                    else:
                        try:
                            normalized_device = "cuda" if val == "gpu" else val
                            new_device = resolve_device(normalized_device)
                            settings["device"] = normalized_device
                            save_settings(settings)
                            _setting_saved(
                                t(settings, 'Cihaz değişikliği için uygulamayı yeniden başlatın.',
                                  'Restart the app to apply the device change.'),
                                new_device,
                            )
                        except RuntimeError as exc:
                            print(_colored(str(exc), COLOR_YELLOW))
                elif idx in (5, 6, 7, 8, 9):
                    val = _bool_value(parts[2])
                    if val is None:
                        _setting_error(settings, 'Değer true veya false olmalı.', 'Value must be true or false.')
                        continue
                    if idx == 5:
                        settings["force_prediction"] = val
                        label = t(settings, 'Zorunlu AI tahmini', 'Forced AI prediction')
                    elif idx == 6:
                        settings["web_research"] = val
                        label = t(settings, 'Web araştırma', 'Web research')
                    elif idx == 7:
                        settings["auto_copy"] = val
                        label = t(settings, 'Cevabı otomatik kopyala', 'Auto-copy answer')
                    elif idx == 8 or idx == 9:
                        settings["persistent_memory"] = val
                        label = t(settings, 'Kalıcı hafıza', 'Persistent memory')
                        if val:
                            context.restore(load_entries(MEMORY_FILE, "cli"))
                    save_settings(settings)
                    _setting_saved(label, val)
                else:
                    _setting_error(settings, 'Geçersiz ayar numarası.', 'Invalid setting number.')
            except ValueError:
                _setting_error(settings, 'Geçersiz değer.', 'Invalid value.')
            continue

        result = predictor.predict(text, settings)
        if settings.get("persistent_memory"):
            save_entries(MEMORY_FILE, "cli", context.snapshot())

        if result.get("pending_math"):
            expr = result.get("pending_expression", "")
            print(f"{COLOR_GRAY}{t(settings, 'İşlem devam ediyor', 'Expression pending')}: {expr} ...\n{COLOR_RESET}")
            continue

        if result.get("math"):
            math_result = result
            has_definite_answer = bool(math_result.get("answer_is_result", math_result.get("math_result")))
            # A definite calculated answer is not "unsure": show it as a
            # confirmed result rather than the classifier's unsure label.
            if has_definite_answer:
                color = COLOR_GREEN
                display_label = t(settings, "Hesaplanabilir", "Calculable")
            else:
                color = ANSWER_COLORS.get(math_result["label_id"], COLOR_RESET)
                display_label = math_result.get("display_label", math_result["label"])
            print(f"{COLOR_CYAN}{t(settings, 'Soru', 'Question')}:{COLOR_RESET} {text}")
            print(f"   {COLOR_BOLD}{t(settings, 'Sınıf', 'Class')}:{COLOR_RESET} {color}{display_label}{COLOR_RESET}")
            math_answer = math_result.get("answer", get_varied_response(math_result["label_id"], text))
            if has_definite_answer:
                answer_prefix = t(settings, "Hesaplanan sonuç", "Calculated result")
                print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{answer_prefix}:{COLOR_RESET} {color}{math_answer}{COLOR_RESET}")
            elif math_result.get("text_result"):
                answer_prefix = t(settings, "Yanıt", "Result")
                print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{answer_prefix}:{COLOR_RESET} {color}{math_answer}{COLOR_RESET}")
            else:
                answer_prefix = t(settings, "Matematik cevabı", "Math answer")
                print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{answer_prefix}:{COLOR_RESET} {color}{math_answer}{COLOR_RESET}")
            if math_result.get("yes_no_answer"):
                print(f"   {COLOR_BOLD}{t(settings, 'Evet / Hayır cevabı', 'Yes / No answer')}:{COLOR_RESET} {_colored(str(math_result['yes_no_answer']), color)}")
            print(f"   {COLOR_GRAY}{t(settings, 'Güven / Confidence', 'Confidence')}: {math_result['confidence']:.2f}{COLOR_RESET}")
            if math_result.get("math") and math_result.get("reason") and (
                    not math_result.get("math_result") or math_result["reason"] != math_answer):
                print(f"   {COLOR_GRAY}{t(settings, 'Hesaplama / karşılaştırma', 'Calculation / comparison')}: {math_result['reason']}{COLOR_RESET}")
            details = math_result.get("details", {})
            if "formula" in details:
                print(f"   {COLOR_GRAY}{details['formula']}{COLOR_RESET}")
            if "count" in details and "kind" in details:
                kind_label = {
                    "harf": t(settings, "Harf", "Letters"),
                    "sesli harf": t(settings, "Sesli harf", "Vowels"),
                    "ünsüz harf": t(settings, "Ünsüz harf", "Consonants"),
                    "letters": t(settings, "Harf", "Letters"),
                    "vowel": t(settings, "Sesli harf", "Vowels"),
                    "consonant": t(settings, "Ünsüz harf", "Consonants"),
                }.get(details["kind"], details["kind"])
                print(f"   {COLOR_GRAY}{kind_label}: {details['count']}{COLOR_RESET}")
            if "letter_count" in details:
                print(f"   {COLOR_GRAY}{t(settings, 'Harf sayısı', 'Letter count')}: {details['letter_count']}{COLOR_RESET}")
            if "counted_letters" in details:
                print(f"   {COLOR_GRAY}{t(settings, 'Sayılan harfler', 'Counted letters')}: {' '.join(details['counted_letters'])}{COLOR_RESET}")
            if "counted_letters" in details:
                print(f"   {COLOR_GRAY}{t(settings, 'Sayılan harfler', 'Counted letters')}: {' '.join(details['counted_letters'])}{COLOR_RESET}")
            if "requested_index" in details:
                print(f"   {COLOR_GRAY}{t(settings, 'İstenen sıra', 'Requested position')}: {details['requested_index']}{COLOR_RESET}")
            if "source_value" in details:
                print(f"   {COLOR_GRAY}{t(settings, 'Değerler', 'Values')}: {details['source_value']} {details['source_unit']} -> {details['converted_value']} {details['target_unit']}{COLOR_RESET}")
            if not has_definite_answer:
                distribution = " | ".join(
                    f"{item['name']}: {item['prob']:.2f}"
                    for item in math_result["probs"]
                )
                print(f"   {COLOR_GRAY}{distribution}{COLOR_RESET}")
            print(f"   {COLOR_GRAY}{t(settings, 'Token hızı', 'Token speed')}: 0 token/s{COLOR_RESET}\n")
            last_question = text
            last_answer = math_answer
            if settings.get("auto_copy") and copy_to_clipboard(math_answer):
                print(f"{COLOR_GRAY}{_copy_message(settings, True)}{COLOR_RESET}")
            if should_show_web_results(math_result, settings):
                results, answer = _show_web_research(text, settings, math_result)
                if answer and math_result.get("label_id") == 2:
                    print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{t(settings, 'Cevap', 'Answer')}:{COLOR_RESET} {COLOR_GREEN}{answer}{COLOR_RESET}\n")
            continue

        label_id = result["label_id"]
        confidence = result["confidence"]
        below_threshold = result["below_threshold"]
        forced_prediction = result["forced_prediction"]
        tokens_per_sec = result["tokens_per_sec"]
        elapsed = result.get("elapsed", 0.0)
        label = result["label"]

        # Confidence gate
        answer_color = ANSWER_COLORS.get(label_id, COLOR_RESET)
        varied = result.get("answer") or get_varied_response(label_id, text)
        varied_color = answer_color

        if below_threshold:
            print(f"{COLOR_MAGENTA}-> {t(settings, 'güven çok düşük', 'confidence too low')}: {confidence:.2f}, {t(settings, 'eşik', 'threshold')}: {settings['min_confidence']}{COLOR_RESET}")
        if forced_prediction:
            print(f"{COLOR_MAGENTA}-> {t(settings, 'AI tahmini zorlandı.', 'AI prediction was forced.')}"
                  f"{COLOR_RESET}")
            print(f"   {COLOR_BOLD}{t(settings, 'Tahmin', 'Prediction')}:{COLOR_RESET} {varied_color}{varied}{COLOR_RESET}  ({_colored(label, answer_color)})  ({t(settings, 'güven', 'confidence')}: {_colored(f'{confidence:.2f}', COLOR_CYAN)})")
            print(f"   {COLOR_GRAY}{t(settings, 'Token hızı', 'Token speed')}: {tokens_per_sec:.1f} token/s  ({t(settings, 'süre', 'duration')}: {elapsed*1000:.1f} ms){COLOR_RESET}\n")
            last_question = text
            last_answer = varied
            if settings.get("auto_copy") and copy_to_clipboard(varied):
                print(f"{COLOR_GRAY}{_copy_message(settings, True)}{COLOR_RESET}")
            if should_show_web_results(result, settings):
                results, answer = _show_web_research(text, settings, result)
                if answer:
                    last_answer = answer
                    print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{t(settings, 'Cevap', 'Answer')}:{COLOR_RESET} {COLOR_GREEN}{answer}{COLOR_RESET}\n")
                    if settings.get("auto_copy") and copy_to_clipboard(answer):
                        print(f"{COLOR_GRAY}{_copy_message(settings, True)}{COLOR_RESET}")
            continue

        print(f"{COLOR_CYAN}{t(settings, 'Soru', 'Question')}:{COLOR_RESET} {COLOR_BOLD}{text}{COLOR_RESET}")
        print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{t(settings, 'Cevap', 'Answer')}:{COLOR_RESET} {varied_color}{varied}{COLOR_RESET}  ({_colored(label, answer_color)})  ({t(settings, 'güven', 'confidence')}: {_colored(f'{confidence:.2f}', COLOR_CYAN)})")
        distribution = " | ".join(
            f"{item['name']}: {item['prob']:.2f}"
            for item in result["probs"]
        )
        print(f"   {COLOR_GRAY}{distribution}{COLOR_RESET}")
        print(f"   {COLOR_GRAY}{t(settings, 'Token hızı', 'Token speed')}: {tokens_per_sec:.1f} token/s  ({t(settings, 'süre', 'duration')}: {elapsed*1000:.1f} ms){COLOR_RESET}\n")

        last_question = text
        last_answer = varied
        if settings.get("auto_copy") and copy_to_clipboard(varied):
            print(f"{COLOR_GRAY}{_copy_message(settings, True)}{COLOR_RESET}")
        if result.get("uncertainty_reason"):
            print(f"   {COLOR_GRAY}{t(settings, 'Belirsizlik', 'Uncertainty')}: {result['uncertainty_reason']}{COLOR_RESET}")
        if result.get("conflict_reason"):
            print(f"   {COLOR_GRAY}{t(settings, 'Çelişki', 'Conflict')}: {result['conflict_reason']}{COLOR_RESET}")
        if result.get("question_type"):
            print(f"   {COLOR_GRAY}{t(settings, 'Soru türü', 'Question type')}: {result['question_type']}{COLOR_RESET}")
        if should_show_web_results(result, settings):
            results, answer = _show_web_research(text, settings, result)
            if answer and result.get("label_id") == 2:
                last_answer = answer
                print(f"{COLOR_MAGENTA}-> {COLOR_BOLD}{t(settings, 'Cevap', 'Answer')}:{COLOR_RESET} {COLOR_GREEN}{answer}{COLOR_RESET}\n")
                if settings.get("auto_copy") and copy_to_clipboard(answer):
                    print(f"{COLOR_GRAY}{_copy_message(settings, True)}{COLOR_RESET}")


if __name__ == "__main__":
    main()
