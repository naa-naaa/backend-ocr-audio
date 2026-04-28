"""
RetailIQ — Tests for OCR & Voice Pipelines
Run with: pytest tests/test_ocr_voice.py -v
"""

import json
import pytest
from unittest.mock import patch, MagicMock
from io import BytesIO
from types import SimpleNamespace

# ─── OCR Tests ─────────────────────────────────────

class TestOCRPipeline:

    def test_clean_ticker(self):
        from utils.field_extractor import clean_ticker
        assert clean_ticker("  infy  ") == "INFY"
        assert clean_ticker("TCS.NS") == "TCSNS"
        assert clean_ticker("HDFC Bank") == "HDFCBANK"
        assert clean_ticker("") == ""

    def test_parse_date(self):
        from utils.field_extractor import parse_date
        assert parse_date("15/04/2024") == "2024-04-15"
        assert parse_date("15-04-2024") == "2024-04-15"
        assert parse_date("15 Apr 2024") == "2024-04-15"
        assert parse_date("") is None
        assert parse_date(None) is None

    def test_contract_note_to_portfolio(self):
        from utils.field_extractor import contract_note_to_portfolio_entry
        ocr_result = {
            "document_type": "contract_note",
            "broker_name": "Zerodha",
            "currency": "INR",
            "trades": [
                {
                    "stock_name": "Infosys Ltd",
                    "ticker_symbol": "INFY",
                    "exchange": "NSE",
                    "trade_type": "BUY",
                    "quantity": 10,
                    "price_per_unit": 1500.50,
                    "gross_amount": 15005.0,
                    "net_amount": 15025.0,
                    "trade_date": "15/04/2024",
                }
            ]
        }
        entries = contract_note_to_portfolio_entry(ocr_result)
        assert len(entries) == 1
        assert entries[0]["ticker"] == "INFY"
        assert entries[0]["quantity"] == 10
        assert entries[0]["trade_type"] == "BUY"
        assert entries[0]["trade_date"] == "2024-04-15"

    def test_contract_note_skips_invalid_rows(self):
        from utils.field_extractor import contract_note_to_portfolio_entry
        ocr_result = {
            "document_type": "contract_note",
            "trades": [
                {"stock_name": "", "quantity": 0},  # Invalid
                {"stock_name": "TCS", "ticker_symbol": "TCS", "quantity": 5, "price_per_unit": 3500},
            ]
        }
        entries = contract_note_to_portfolio_entry(ocr_result)
        assert len(entries) == 1
        assert entries[0]["ticker"] == "TCS"

    def test_extract_claims_for_validation(self):
        from utils.field_extractor import extract_claims_for_validation
        ocr_result = {
            "document_type": "second_opinion",
            "source_platform": "Moneycontrol",
            "subject_stock": "Reliance Industries",
            "ticker_symbol": "RELIANCE",
            "claims": [
                {"claim_text": "Target price ₹3500", "claim_type": "price_target", "stated_value": "3500", "timeframe": "12 months"},
            ],
            "overall_sentiment": "bullish",
            "recommendation": "buy",
        }
        result = extract_claims_for_validation(ocr_result)
        assert result["ticker"] == "RELIANCE"
        assert result["external_recommendation"] == "buy"
        assert "₹3500" in result["claims_summary"]
        assert "validation_prompt" in result

    def test_balance_sheet_to_pipeline_context(self):
        from utils.field_extractor import balance_sheet_to_pipeline_context
        ocr_result = {
            "document_type": "balance_sheet",
            "company_name": "HDFC Bank",
            "ticker_symbol": "HDFCBANK",
            "period": "FY2024",
            "income_statement": {"revenue": 150000, "net_profit": 16000, "eps": 211},
            "balance_sheet": {"total_assets": 2500000, "debt": 200000},
            "ratios": {"pe_ratio": 18.5, "debt_to_equity": 0.8, "roe": 17.2},
            "confidence": "high",
        }
        ctx = balance_sheet_to_pipeline_context(ocr_result)
        assert "HDFC Bank" in ctx["context_text"]
        assert "18.5" in ctx["context_text"]
        assert ctx["ticker"] == "HDFCBANK"

    def test_extract_pipeline_query_contract_note(self):
        from ocr.ocr_pipeline import extract_pipeline_query
        result = {
            "document_type": "contract_note",
            "trades": [{"stock_name": "TCS", "ticker_symbol": "TCS", "trade_type": "BUY", "quantity": 5, "price_per_unit": 3500}]
        }
        query = extract_pipeline_query(result)
        assert "TCS" in query
        assert "BUY" in query.upper() or "bought" in query.lower() or "buy" in query.lower()

    def test_extract_pipeline_query_qr_code(self):
        from ocr.ocr_pipeline import extract_pipeline_query
        result = {"document_type": "qr_code", "primary_url": "https://www.sebi.gov.in/filing/12345"}
        query = extract_pipeline_query(result)
        assert "sebi.gov.in" in query


# ─── Voice Tests ──────────────────────────────────

class TestVoicePipeline:

    def test_normalise_english_query(self):
        from voice.whisper_pipeline import normalise_query
        q = "what is the pe ratio of infosys"
        result = normalise_query(q)
        assert result[0].isupper()  # Capitalised
        assert "?" in result  # Question mark added

    def test_normalise_hinglish_query(self):
        from voice.whisper_pipeline import normalise_query
        q = "reliance ka pe ratio kya hai"
        result = normalise_query(q)
        # Should be normalised
        assert len(result) > 0

    def test_detect_language_hint_english(self):
        from voice.whisper_pipeline import detect_language_hint
        assert detect_language_hint("What is the revenue of TCS?") == "en"

    def test_detect_language_hint_hinglish(self):
        from voice.whisper_pipeline import detect_language_hint
        assert detect_language_hint("yeh share kya hai pe ratio kya hai") == "hi"

    def test_auto_select_backend_uses_cpu_on_cpu_only_machine(self):
        import sys
        from voice import whisper_pipeline

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules, {"torch": fake_torch}, clear=False), patch.dict(whisper_pipeline.os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            assert whisper_pipeline._auto_select_backend() == whisper_pipeline.WhisperBackend.LOCAL_CPU

    def test_auto_select_backend_falls_back_to_cpu_without_openai(self):
        import sys
        from voice import whisper_pipeline

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules, {"torch": fake_torch}, clear=False), patch.dict(whisper_pipeline.os.environ, {}, clear=True):
            assert whisper_pipeline._auto_select_backend() == whisper_pipeline.WhisperBackend.LOCAL_CPU

    def test_auto_select_model_size_uses_small_on_cpu(self):
        from voice.whisper_pipeline import _auto_select_model_size, WhisperBackend, WhisperModelSize
        assert _auto_select_model_size(WhisperModelSize.MEDIUM, WhisperBackend.LOCAL_CPU) == WhisperModelSize.SMALL
        assert _auto_select_model_size(WhisperModelSize.MEDIUM, WhisperBackend.OPENAI_API) == WhisperModelSize.MEDIUM

    def test_fallback_from_cpu_can_use_openai_with_key(self):
        from voice import whisper_pipeline
        with patch.dict(whisper_pipeline.os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            assert whisper_pipeline._select_fallback_backend(whisper_pipeline.WhisperBackend.LOCAL_CPU) == whisper_pipeline.WhisperBackend.OPENAI_API

    def test_fallback_from_gpu_can_use_openai_with_key(self):
        from voice import whisper_pipeline
        with patch.dict(whisper_pipeline.os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            assert whisper_pipeline._select_fallback_backend(whisper_pipeline.WhisperBackend.LOCAL_GPU) == whisper_pipeline.WhisperBackend.OPENAI_API

    def test_openai_failure_falls_back_to_local_cpu(self):
        from voice import whisper_pipeline

        fake_openai_error = RuntimeError("boom")

        def fake_openai(*args, **kwargs):
            raise fake_openai_error

        def fake_local(*args, **kwargs):
            return {
                "transcript": "what is the P E ratio of Infosys",
                "detected_language": "en",
                "duration_seconds": 1.0,
                "model": "faster-whisper-small",
                "device": "cpu",
            }

        with patch.object(whisper_pipeline, "transcribe_openai_api", side_effect=fake_openai), patch.object(whisper_pipeline, "transcribe_local", side_effect=fake_local):
            result = whisper_pipeline.transcribe_audio(b"abc", backend=whisper_pipeline.WhisperBackend.OPENAI_API, model_size=whisper_pipeline.WhisperModelSize.MEDIUM)

        assert result["backend_used"] == whisper_pipeline.WhisperBackend.LOCAL_CPU.value
        assert result["fallback_used"] is True
        assert "Infosys" in result["normalised_query"]

    def test_enrich_voice_query_no_profile(self):
        from utils.field_extractor import enrich_voice_query
        transcription = {
            "normalised_query": "What is the P/E ratio of Infosys?",
            "original_transcript": "what is the pe ratio of infosys",
            "detected_language": "en",
            "language_hint": "en",
        }
        result = enrich_voice_query(transcription)
        assert result["query"] == "What is the P/E ratio of Infosys?"
        assert result["input_modality"] == "voice"
        assert "user_context" not in result

    def test_enrich_voice_query_with_profile(self):
        from utils.field_extractor import enrich_voice_query
        transcription = {
            "normalised_query": "Should I invest in HDFC Bank?",
            "original_transcript": "should i invest in hdfc bank",
            "detected_language": "en",
            "language_hint": "en",
        }
        profile = {"risk_level": "low", "experience": "beginner", "investment_horizon": "long_term", "detected_bias": "FOMO"}
        result = enrich_voice_query(transcription, user_profile=profile)
        assert result["user_context"]["risk_level"] == "low"
        assert result["user_context"]["detected_bias"] == "FOMO"


# ─── Pipeline Bridge Tests ─────────────────────────

class TestPipelineBridge:

    def test_prepare_for_pipeline_voice(self):
        from utils.field_extractor import prepare_for_pipeline
        data = {
            "normalised_query": "Is Wipro a good buy?",
            "original_transcript": "is wipro good buy",
            "detected_language": "en",
            "language_hint": "en",
        }
        result = prepare_for_pipeline("voice_query", data)
        assert result["input_modality"] == "voice"
        assert result["query"] == "Is Wipro a good buy?"

    def test_prepare_for_pipeline_qr_code(self):
        from utils.field_extractor import prepare_for_pipeline
        data = {
            "document_type": "qr_code",
            "primary_url": "https://www.sebi.gov.in/ipo/123",
            "is_sebi_filing": True,
        }
        result = prepare_for_pipeline("ocr_qr_code", data)
        assert result["is_sebi_filing"] is True
        assert "sebi.gov.in" in result["query"]

    def test_prepare_for_pipeline_second_opinion(self):
        from utils.field_extractor import prepare_for_pipeline
        data = {
            "document_type": "second_opinion",
            "source_platform": "Twitter",
            "subject_stock": "Paytm",
            "ticker_symbol": "PAYTM",
            "claims": [{"claim_text": "Will moon 300%", "claim_type": "price_target", "stated_value": "300%", "timeframe": "1 month"}],
            "overall_sentiment": "bullish",
            "recommendation": "buy",
        }
        result = prepare_for_pipeline("ocr_second_opinion", data)
        assert result["input_modality"] == "image_ocr"
        assert "Paytm" in result["query"]
