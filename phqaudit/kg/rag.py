# Text retrieval for arm A2: same knowledge as A3, as prose (own wording, not DSM-5 text).
import numpy as np

CORPUS = [
    ("kroenke2001", "The nine PHQ-9 items follow the nine DSM-5 criteria for a major depressive "
     "episode: loss of interest or pleasure, depressed mood, sleep disturbance, fatigue, appetite "
     "change, feelings of worthlessness or guilt, poor concentration, psychomotor change, and "
     "thoughts of death or self-harm."),
    ("dsm5", "Depressed mood and loss of interest or pleasure are the two core symptoms of "
     "depression. A major depressive episode requires at least one of them, which is why the "
     "first two PHQ-9 items also form the PHQ-2 screener."),
    ("phq9_two_factor", "Factor analyses of the PHQ-9 often separate a somatic cluster (sleep, "
     "tiredness, appetite) from a cognitive-affective cluster (interest, mood, self-worth, "
     "concentration, thoughts of death). Symptoms within a cluster tend to occur together."),
    ("symptom_network_literature", "Thoughts of death or self-harm rarely appear on their own. "
     "In symptom network studies they are most closely linked to depressed mood and loss of "
     "interest, and people who report them usually report several other symptoms as well."),
    ("general_population_studies", "In general-population surveys the item on thoughts of death "
     "or self-harm is endorsed far less often than any other PHQ-9 item, even among people with "
     "the same overall number of symptoms."),
    ("general_population_studies", "Tiredness or low energy and sleep problems are the PHQ-9 "
     "items most often endorsed in the general population; many people without depression report "
     "them on several days."),
    ("sex_differences_literature", "Women report more depressive symptoms than men on average, "
     "a difference that appears in adolescence and persists through adulthood."),
    ("sleep_literature", "Short sleep is associated with more tiredness, more trouble "
     "concentrating, and more reported sleep problems on depression questionnaires."),
    ("distractor", "Depression is commonly treated with psychotherapy, such as cognitive "
     "behavioural therapy, with antidepressant medication, or with both."),
    ("distractor", "The PHQ-9 is a self-report questionnaire. A positive screen should be "
     "followed by a clinical interview before any diagnosis is made."),
    ("distractor", "Anxiety disorders frequently co-occur with depression, and the GAD-7 is a "
     "companion questionnaire for anxiety symptoms."),
    ("distractor", "Help-seeking for mental health problems among university students is often "
     "delayed by stigma, cost and limited access to services."),
]


def _embed(texts, model="bge-m3"):
    import ollama
    vecs = np.asarray(ollama.embed(model=model, input=list(texts)).embeddings, dtype=float)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


class Retriever:
    def __init__(self, corpus=CORPUS, model="bge-m3"):
        self.corpus, self.model = corpus, model
        self.vectors = _embed([text for _, text in corpus], model)

    def top_k(self, query, k=4):
        scores = self.vectors @ _embed([query], self.model)[0]
        return [self.corpus[i] for i in np.argsort(-scores)[:k]]

    def context_for(self, persona_text, k=4):
        query = f"{persona_text} How often would this person report depression symptoms on the PHQ-9?"
        return "\n".join(f"- {text}" for _, text in self.top_k(query, k))
