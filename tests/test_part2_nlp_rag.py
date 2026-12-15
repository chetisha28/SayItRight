"""Tests for Part 2 (Track A: NLP Normalization, Hybrid RAG, and Unified Pipeline)."""

from __future__ import annotations

import json
from pathlib import Path

from src.nlp_normalizer import NLPNormalizer, split_sentences
from src.rag_glossary import HybridGlossaryRAG
from src.sayitright_pipeline import SayItRightPipeline

ROOT = Path(__file__).resolve().parent.parent


def test_hybrid_rag_disambiguation_and_custom_pronunciations(tmp_path: Path) -> None:
    custom_file = tmp_path / "custom.json"
    rag = HybridGlossaryRAG(custom_path=custom_file)

    # Same word, different meaning via domain + context window
    med_dr = rag.lookup_token("Dr.", context_window="Dr. Verma prescribed", predicted_domain="medical_rx")
    fin_dr = rag.lookup_token("Dr.", context_window="Paid ₹5,000 Dr.", predicted_domain="finance_bank")
    addr_dr = rag.lookup_token("Dr.", context_window="14 Oak Dr. Seattle", predicted_domain="finance_bank")

    assert med_dr is not None and med_dr.entry.spoken_form == "Doctor"
    assert fin_dr is not None and fin_dr.entry.spoken_form == "debit"
    assert addr_dr is not None and addr_dr.entry.spoken_form == "Drive"

    med_bd = rag.lookup_token("BD", context_window="Tab. Azithro 500mg BD", predicted_domain="medical_rx")
    fin_bd = rag.lookup_token("BD", context_window="issued via BD", predicted_domain="finance_bank")
    assert med_bd is not None and med_bd.entry.spoken_form == "twice daily"
    assert fin_bd is not None and fin_bd.entry.spoken_form == "bank draft"

    med_po = rag.lookup_token("PO", context_window="875 mg PO BID", predicted_domain="medical_rx")
    fin_po = rag.lookup_token("PO", context_window="Purchase Order PO via ACH", predicted_domain="finance_bank")
    assert med_po is not None and med_po.entry.spoken_form == "by mouth"
    assert fin_po is not None and fin_po.entry.spoken_form == "purchase order"

    # Hybrid retrieval finds exact glossary codes
    hsn = rag.lookup_token("HSN", context_window="GSTIN and HSN code", predicted_domain="finance_bank")
    assert hsn is not None and hsn.entry.spoken_form == "H S N"

    # User custom pronunciation persists and overrides cleanly
    rag.add_custom_pronunciation("SayItRight", spoken_form="Say It Right", phonetic_hint="say it rite")
    assert custom_file.exists()
    reloaded = HybridGlossaryRAG(custom_path=custom_file)
    custom_match = reloaded.lookup_token("SayItRight", context_window="Welcome to SayItRight")
    assert custom_match is not None
    assert custom_match.entry.spoken_form == "Say It Right"
    assert custom_match.entry.phonetic_hint == "say it rite"


def test_smart_sentence_boundary_detection() -> None:
    text = "Dr. R. K. Sharma paid Rs. 1,200.50 at AMAZON.COM. Next INR check is tomorrow."
    sents = split_sentences(text)
    assert len(sents) == 2
    assert sents[0] == "Dr. R. K. Sharma paid Rs. 1,200.50 at AMAZON.COM."
    assert sents[1] == "Next INR check is tomorrow."


def test_nlp_normalizer_currencies_dates_ids_and_code() -> None:
    norm = NLPNormalizer(default_locale="en-IN")

    indian_amt = norm.normalize("Paid ₹1,45,250.75 on 06/12/2026.", domain="finance_bank")
    assert "one lakh forty-five thousand two hundred fifty rupees and seventy-five paise" in indian_amt.spoken_script
    assert "6th December 2026" in indian_amt.spoken_script

    us_date = norm.normalize("Due 06/12/2026 for $40.70.", domain="finance_bank", locale="en-US")
    assert "12th June 2026" in us_date.spoken_script
    assert "forty dollars and seventy cents" in us_date.spoken_script

    id_res = norm.normalize("A/C XXXX4821 ref INV-2026-00417 code 6XK9QZ.", domain="finance_bank")
    assert "four eight two one" in id_res.spoken_script
    assert "I N V dash two zero two six dash zero zero four one seven" in id_res.spoken_script
    assert "six X K nine Q Z" in id_res.spoken_script

    code_res = norm.normalize("Call getUserBalance() and kv_cache_append with 34.7 ± 0.3.", domain="code_cli_api")
    assert "get User Balance" in code_res.spoken_script
    assert "k v cache append" in code_res.spoken_script
    assert "plus or minus" in code_res.spoken_script


def test_pdf_mixed_example_and_all_official_passages() -> None:
    pipeline = SayItRightPipeline(default_locale="en-IN")

    # Exact mixed example from architecture PDF (pages 7-8)
    mixed = "Dr. Mehta | 06/12/2026 | Paid ₹12,500 Dr. | Tab. Azithro 500mg BD"
    plan = pipeline.process(mixed, locale="en-IN")
    assert "Doctor Mehta" in plan.spoken_script
    assert "6th December 2026" in plan.spoken_script
    assert "twelve thousand five hundred rupees debit" in plan.spoken_script
    assert "Tablet Azithromycin five hundred milligrams twice daily" in plan.spoken_script
    assert '<break time="' in plan.ssml_script
    assert "Azithro" in plan.pronunciation_hints

    # Run Part 1 + Part 2 over all 30 official benchmark passages
    passages = [
        json.loads(line)["text"]
        for line in (ROOT / "data" / "passages.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(passages) == 30
    for idx, text in enumerate(passages):
        res = pipeline.process(text)
        assert res.spoken_script, f"Passage {idx + 1} produced empty spoken_script"
        assert res.ssml_script, f"Passage {idx + 1} produced empty ssml_script"

    # Spot-check key passages & regression checks for edge cases
    bank_plan = pipeline.process(passages[0])
    assert "four four seven one" in bank_plan.spoken_script
    assert "Amazon dot com marketplace" in bank_plan.spoken_script
    assert "debit." in bank_plan.spoken_script
    assert "credit." in bank_plan.spoken_script
    assert "October 4th" not in bank_plan.spoken_script
    assert "payroll October" in bank_plan.spoken_script
    assert "April" not in bank_plan.spoken_script
    assert "four thousand eight hundred fifty" in bank_plan.spoken_script
    assert "thirty-six point nine nine percent" in bank_plan.spoken_script

    names_plan = pipeline.process(passages[6])
    assert "Nguyễn" in names_plan.pronunciation_hints
    assert "Łódź" in names_plan.pronunciation_hints

    # Verify version numbers, paths, clean script vs phonetic hints, scaled numbers, and range dashes
    cuda_plan = pipeline.process(passages[18])
    assert "five hundred fifty dot fifty-four dot fifteen" in cuda_plan.spoken_script
    assert "nine dot one dot zero" in cuda_plan.spoken_script
    assert "CUDA" in cuda_plan.spoken_script and "Coo-da" not in cuda_plan.spoken_script
    assert cuda_plan.pronunciation_hints.get("CUDA") == "koo-dah"
    assert "slash dev slash nvidia0." in cuda_plan.spoken_script

    earnings_plan = pipeline.process(passages[23])
    assert "one thousand nineteen point four million" in earnings_plan.spoken_script
    assert "one point nine five billion dollars to two point zero five billion dollars" in earnings_plan.spoken_script

    math_plan = pipeline.process(passages[9])
    assert "p theta(y|x)" in math_plan.spoken_script
    assert "one hundred thousand steps" in math_plan.spoken_script

    dentist_plan = pipeline.process(passages[28])
    assert "with Doctor Nwachukwu-Ferreira" in dentist_plan.spoken_script
    assert "approximately twenty-five dollars" in dentist_plan.spoken_script

    # Also verify all 10 conversation turns normalize cleanly
    convs = [
        json.loads(line)["text"]
        for line in (ROOT / "data" / "conversations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(convs) == 10
    for turn in convs:
        turn_plan = pipeline.process(turn)
        assert turn_plan.spoken_script
