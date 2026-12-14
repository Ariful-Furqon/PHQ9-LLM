# Prompts for arms A0-A5; PHQ-9 wording from Kroenke et al. (2001).
from ..data import ITEMS

STEM = "Over the last 2 weeks, how often have you been bothered by any of the following problems?"
PHQ9_ITEMS = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself, or that you are a failure or have let yourself or your family down",
    "Trouble concentrating on things, such as reading the newspaper or watching television",
    "Moving or speaking so slowly that other people could have noticed, or the opposite: "
    "being so fidgety or restless that you have been moving around a lot more than usual",
    "Thoughts that you would be better off dead, or of hurting yourself in some way",
]
OPTIONS = ["Not at all", "Several days", "More than half the days", "Nearly every day"]

ARMS = {
    "A0": "naive batch",
    "A1": "persona",
    "A2": "persona + text retrieval",
    "A3": "persona + KG (qualitative)",
    "A4": "persona + KG (quantitative)",
    "A5": "persona + KG (shuffled control)",
}
CONTEXT_ARMS = ("A2", "A3", "A4", "A5")

SYSTEM = ("You are taking part in a health survey. Answer every question as the person described, "
          "honestly and from their point of view.")


def questionnaire(options_reversed=False):
    opts = list(enumerate(OPTIONS))
    if options_reversed:
        opts = opts[::-1]
    scale = "; ".join(f"{v} = {label}" for v, label in opts)
    lines = [f"q{i}. {text}" for i, text in enumerate(PHQ9_ITEMS, 1)]
    return f"{STEM}\nAnswer each item with a number: {scale}.\n\n" + "\n".join(lines)


def answer_format():
    keys = ", ".join(f'"{k}": <0-3>' for k in ITEMS)
    return f"Reply with JSON only, in this form: {{{keys}}}"


def respondent_prompt(persona, context=None, options_reversed=False):
    # One respondent per call (arms A1-A5). context: background text for A2-A5.
    parts = [persona]
    if context:
        parts.append("Background knowledge about how these symptoms behave in real "
                     "populations (use it to answer realistically):\n" + context)
    parts += [questionnaire(options_reversed), answer_format()]
    return "\n\n".join(parts)


def batch_prompt(n_rows, population_desc="university students"):
    # Arm A0: the whole dataset in one go.
    keys = ", ".join(f'"{k}": <0-3>' for k in ITEMS)
    return (f"Create a realistic dataset of PHQ-9 responses from {n_rows} different "
            f"{population_desc}.\n\n{questionnaire()}\n\nReply with a JSON object of the form "
            f'{{"rows": [{{{keys}}}, ...]}} containing exactly {n_rows} rows and nothing else.')


POPULATION_DESC = {
    "NHANES": "young adults aged 18-25 in the United States",
    "Mexico": "medical students at a private university in Mexico",
    "Bangladesh": "university students in Bangladesh",
}
