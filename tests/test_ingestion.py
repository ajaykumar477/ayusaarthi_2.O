from pathlib import Path

from backend.app.services.ingestion import load_bytes


def test_load_bytes_uses_mime_type_for_google_sheet_name():
    docs = load_bytes(
        b"topic,instructions\nVPN,Connect to the VPN",
        "support.gsheet",
        "application/vnd.google-apps.spreadsheet",
    )

    assert docs[0].page_content == "topic: VPN, instructions: Connect to the VPN"
    assert docs[0].metadata["source"] == "support.gsheet"


def test_load_bytes_accepts_supported_filename_suffix():
    docs = load_bytes(b"reset password", "instructions.txt", "text/plain")

    assert docs[0].page_content == "reset password"
    assert Path(docs[0].metadata["source"]).name == "instructions.txt"
