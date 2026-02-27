# from transformers import AutoTokenizer, AutoModelForSequenceClassification
# import torch
# import torch.nn.functional as F

# MODEL_NAME = "roberta-base-openai-detector"

# class TextAIDetector:
#     def __init__(self):
#         self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
#         self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
#         self.model.eval()

#     def predict(self, text: str):
#         inputs = self.tokenizer(
#             text,
#             return_tensors="pt",
#             truncation=True,
#             padding=True,
#             max_length=512
#         )

#         with torch.no_grad():
#             outputs = self.model(**inputs)
#             probabilities = F.softmax(outputs.logits, dim=1)

#         ai_prob = probabilities[0][1].item()
#         human_prob = probabilities[0][0].item()

#         if ai_prob >= 0.75:
#             verdict = "Likely AI-generated"
#         elif ai_prob <= 0.25:
#             verdict = "Likely Human-written"
#         else:
#             verdict = "Uncertain / Mixed"

#         return {
#             "ai_probability": round(ai_prob, 4),
#             "human_probability": round(human_prob, 4),
#             "verdict": verdict
#         }

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

MODEL_NAME = "roberta-base-openai-detector"

class TextAIDetector:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(self.device)
        self.model.eval()

        # Normalize id2label for safe matching
        self.id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}

    def predict(self, text: str):
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probs = F.softmax(logits, dim=1)[0]  # shape: [num_labels]

        # Find which index corresponds to "ai"/"fake" vs "human"/"real"
        ai_idx = None
        human_idx = None

        for idx, label in self.id2label.items():
            if any(x in label for x in ["ai", "fake", "generated"]):
                ai_idx = idx
            if any(x in label for x in ["human", "real"]):
                human_idx = idx

        # Fallback if labels are just LABEL_0/LABEL_1
        if ai_idx is None or human_idx is None:
            # If unknown, DON'T guess silently: treat 1 as "ai" but you can swap if needed
            ai_idx, human_idx = 1, 0

        ai_prob = probs[ai_idx].item()
        human_prob = probs[human_idx].item()

        if ai_prob >= 0.75:
            verdict = "Likely AI-generated"
        elif ai_prob <= 0.25:
            verdict = "Likely Human-written"
        else:
            verdict = "Uncertain / Mixed"

        return {
            "ai_probability": round(ai_prob, 4),
            "human_probability": round(human_prob, 4),
            "verdict": verdict,
        }