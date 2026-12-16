
import pandas as pd
from bs4 import BeautifulSoup
from langchain_core.documents import Document


def clean_html_content(content):
    if pd.isna(content):
        return ""

    soup = BeautifulSoup(str(content), "html.parser")

    # Preserve hyperlinks as readable source URLs
    for anchor in soup.find_all("a"):
        url = anchor.get("href")
        label = anchor.get_text(" ", strip=True)

        if url:
            anchor.replace_with(f"{label}: {url}")

    # Preserve line breaks
    for br in soup.find_all("br"):
        br.replace_with("\n")

    return soup.get_text(separator="\n", strip=True)


def load_excel(file_path):
    df = pd.read_excel(file_path)
    required_columns = [
        "Document_ID",
        "Credit Card_Name",
        "Features Benefits and Comparison"
    ]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Required Excel columns are missing: " + ", ".join(missing_columns)
        )
    documents = []
    source = str(file_path)

    for _, row in df.iterrows():
        document_id = str(row["Document_ID"])
        card_name = str(row["Credit Card_Name"])
        content = clean_html_content(
            row["Features Benefits and Comparison"]
        )
        if not content.strip():
            continue
        page_content = f"""
Credit Card Name: {card_name}
Document ID: {document_id}
Features, Benefits and Comparison:
{content}
"""
        metadata = {
            "document_id": document_id,
            "credit_card_name": card_name,
            "source": source
        }
        documents.append(
            Document(
                page_content=page_content,
                metadata=metadata
            )
        )

    return documents


if __name__ == "__main__":

    docs = load_excel("data/hdfc_credit_cards.xlsx")

    print(f"Documents loaded: {len(docs)}")

    for doc in docs:
        print(doc.metadata)
        print(doc.page_content)
