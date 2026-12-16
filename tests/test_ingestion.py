import pandas as pd
import pytest

from src.ingestion.excel_loader import load_excel


def test_load_excel(tmp_path):
    path = tmp_path / "cards.xlsx"
    pd.DataFrame({
        "Document_ID": [1, 2],
        "Credit Card_Name": ["Card A", "Card B"],
        "Features Benefits and Comparison": [
            "<p>Airport lounge access</p>",
            "<br>",
        ],
    }).to_excel(path, index=False)

    documents = load_excel(path)

    assert len(documents) == 1
    assert documents[0].metadata["document_id"] == "1"
    assert documents[0].metadata["credit_card_name"] == "Card A"
    assert "Airport lounge access" in documents[0].page_content
    assert documents[0].metadata["source"] == str(path)


def test_load_excel_requires_columns(tmp_path):
    path = tmp_path / "cards.xlsx"
    pd.DataFrame({"Document_ID": [1]}).to_excel(path, index=False)

    with pytest.raises(ValueError, match="Required Excel columns are missing"):
        load_excel(path)