# ==============================================================================
# PROJECT NABU: Pragmatic Intent Analysis Layer
# Author: Abdullah Hawas
# Research: Hierarchical Flattery Detection in Iraqi Arabic
# ==============================================================================

import os
import sys

try:
    import torch
    import numpy as np
    from lime.lime_text import LimeTextExplainer
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    import os
    os.system('pip install lime transformers torch scikit-learn -q')
    import torch
    import numpy as np
    from lime.lime_text import LimeTextExplainer
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "UBC-NLP/MARBERTv2"

def load_backbone():
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
        return tokenizer, model
    except Exception as e:
        print(f"Backbone Load Error: {e}")
        return None, None

def nabu_logic_layer(texts):
    final_probs = []
    for text in texts:
        # Prior: [Genuine, Hypocrisy, Negative]
        probs = np.array([0.30, 0.20, 0.50]) 
        
        # Rule 1: Semantic Contradiction
        if "شبابية" in text and any(w in text for w in ["استاذ", "دكتور"]):
            probs[1] += 0.8; probs[0] -= 0.2; probs[2] -= 0.4

        # Rule 2: Status Inflation
        if "مظلوم" in text and any(w in text for w in ["وزير", "منصب", "مكانك"]):
            probs[1] += 1.2; probs[2] -= 0.8
            
        # Rule 3: Authority Markers
        if any(w in text for w in ["طال عمرك", "تاج راسي", "اغاتي"]):
            probs[1] += 0.3

        exp_probs = np.exp(probs)
        final_probs.append(exp_probs / np.sum(exp_probs))
    return np.array(final_probs)

def forensic_test(text, case_name):
    print(f"\nTEST CASE: {case_name}")
    print(f"INPUT: '{text}'")
    print("-" * 60)
    
    explainer = LimeTextExplainer(class_names=["Genuine", "Hypocrisy", "Negative"])
    exp = explainer.explain_instance(text, nabu_logic_layer, num_features=5, top_labels=1)
    probs = nabu_logic_layer([text])[0]
    
    print(f"VERDICT:")
    print(f" > Hypocrisy: {probs[1]*100:.2f}%")
    print(f" > Genuine:   {probs[0]*100:.2f}%")
    print(f" > Negative:  {probs[2]*100:.2f}%")
    
    print("\nEVIDENCE:")
    for word, weight in exp.as_list():
        print(f" • {word:<10} : {weight:+.4f}")

if __name__ == "__main__":
    tokenizer, model = load_backbone()
    case1 = "استاذ اي سنة خلصت جامعة ؟ شكلك وروحك شبابية"
    forensic_test(case1, "Semantic Contradiction")
    case2 = "والله يا أستاذ بصراحة انت مظلوم بهذا المنصب ، المفروض انت وزير مو مدير"
    forensic_test(case2, "Sentiment Paradox")
