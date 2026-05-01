"""Main entrypoint for terminal support triage agent."""

from __future__ import annotations

import csv
import os
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Protocol, TextIO

from tqdm import tqdm

from classifier import classify_ticket
from config import GREETINGS
from decision_engine import filter_retrieved_documents, make_decision
from input_handler import load_tickets
from logger import log_ticket
from preprocess import preprocess_text
from responder import compose_response
from retriever import SupportDocRetriever
from scraper import scrape_or_load_corpus
from utils import LOG_PATH, OUTPUT_CSV_PATH, TICKETS_CSV_PATH, ensure_directories


OUTPUT_FIELDS = ["ticket_id", "request_type", "product_area", "decision", "response"]
ESCALATION_RESPONSE = (
    "This issue requires further review. A support specialist will assist you shortly."
)


@dataclass
class TicketResult:
    ticket_id: str
    cleaned_text: str
    request_type: str
    request_confidence: float
    product_area: str
    product_confidence: float
    retrieved_docs: List[Dict[str, object]]
    decision: str
    reason: str
    triggered_rule: int
    similarity_score: float
    keyword_overlap: float
    domain_aligned: bool
    decision_path: str
    response: str


class Retriever(Protocol):
    def retrieve(
        self,
        query: str,
        product_area: str | None = None,
        top_k: int = 3,
    ) -> tuple[List[Dict[str, object]], float]:
        """Return top matching documents and the top similarity score."""


class EmptyRetriever:
    """Fallback retriever used only when the document index cannot be built."""

    def retrieve(
        self, query: str, product_area: str | None = None, top_k: int = 3
    ) -> tuple[list[dict[str, object]], float]:
        return [], 0.0


def print_banner() -> None:
    print("=" * 40)
    print("SUPPORT TRIAGE AGENT v1.0")
    print("=" * 40)


def initialize_log() -> None:
    """Start a fresh log file for this pipeline run."""
    try:
        with open(LOG_PATH, "w", encoding="utf-8") as fh:
            fh.write("SUPPORT TRIAGE AGENT LOG\n")
            fh.write(f"Started: {datetime.now().isoformat(timespec='seconds')}\n\n")
    except PermissionError:
        print(f"Warning: unable to reset log file because it is locked: {LOG_PATH}")


def safe_log_ticket(**kwargs: object) -> None:
    """Write ticket logs without interrupting CSV generation."""
    try:
        log_ticket(**kwargs)
    except PermissionError as err:
        if not getattr(safe_log_ticket, "_warned", False):
            print(f"Warning: unable to write ticket log: {err}")
            safe_log_ticket._warned = True


def open_output_csv() -> tuple[TextIO, str]:
    """Open the preferred output CSV path, with fallbacks if files are locked."""
    output_path = OUTPUT_CSV_PATH
    try:
        return open(output_path, "w", newline="", encoding="utf-8"), output_path
    except PermissionError:
        fallback_name = f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        output_path = os.path.join(os.path.dirname(OUTPUT_CSV_PATH), fallback_name)
        print(f"output.csv is locked; writing to {fallback_name} instead.")

    try:
        return open(output_path, "w", newline="", encoding="utf-8"), output_path
    except PermissionError:
        local_path = os.path.abspath("output.csv")
        print(f"Warning: output directory is locked; writing to {local_path} instead.")
        return open(local_path, "w", newline="", encoding="utf-8"), local_path


def build_greeting_result(ticket_id: str, cleaned_text: str) -> TicketResult:
    """Return a deterministic response for simple greetings."""
    return TicketResult(
        ticket_id=ticket_id,
        cleaned_text=cleaned_text,
        request_type="FAQ",
        request_confidence=1.0,
        product_area="General",
        product_confidence=1.0,
        retrieved_docs=[],
        decision="ANSWER",
        reason="Greeting detected",
        triggered_rule=0,
        similarity_score=1.0,
        keyword_overlap=1.0,
        domain_aligned=True,
        decision_path="greeting_short_circuit",
        response="Hello! Please describe your issue so I can assist you.",
    )


def build_error_result(ticket_id: str, cleaned_text: str, err: Exception) -> TicketResult:
    """Return a safe escalation result when a ticket fails unexpectedly."""
    return TicketResult(
        ticket_id=ticket_id,
        cleaned_text=cleaned_text,
        request_type="FAQ",
        request_confidence=0.0,
        product_area="General",
        product_confidence=0.0,
        retrieved_docs=[],
        decision="ESCALATE",
        reason=f"Unhandled error: {err}",
        triggered_rule=6,
        similarity_score=0.0,
        keyword_overlap=0.0,
        domain_aligned=False,
        decision_path="error_fallback",
        response=ESCALATION_RESPONSE,
    )


def process_ticket(ticket: Dict[str, str], retriever: Retriever) -> TicketResult:
    """Run one ticket through preprocess, classify, retrieve, decide, and respond."""
    ticket_id = ticket.get("ticket_id", "")
    issue_text = ticket.get("issue_text", "")
    cleaned_text = ""

    try:
        cleaned_text, original_text = preprocess_text(issue_text)
        if original_text.lower().strip() in GREETINGS:
            return build_greeting_result(ticket_id, cleaned_text)

        classification = classify_ticket(cleaned_text)
        request_type = str(classification["request_type"])
        request_confidence = float(classification["request_confidence"])
        product_area = str(classification["product_area"])
        product_confidence = float(classification["product_confidence"])

        retrieved_docs, _top_score = retriever.retrieve(
            query=cleaned_text,
            product_area=product_area,
            top_k=3,
        )
        
        # Filter documents: keep only those with similarity >= 0.12 AND overlap >= 0.2
        retrieved_docs = filter_retrieved_documents(retrieved_docs)
        
        decision_payload = make_decision(
            original_text=original_text,
            request_type=request_type,
            product_area=product_area,
            retrieved_docs=retrieved_docs,
        )
        decision = str(decision_payload["decision"])
        response_mode = str(decision_payload.get("response_mode", "escalation"))
        response = compose_response(
            decision=decision,
            response_mode=response_mode,
            retrieved_docs=retrieved_docs,
            query_text=original_text,
        )
        reason = str(decision_payload["reason"])
        triggered_rule = int(decision_payload["triggered_rule"])
        if decision == "ANSWER" and response == ESCALATION_RESPONSE:
            decision = "ESCALATE"
            response_mode = "escalation"
            reason = "Generated response failed query keyword sanity check"
            triggered_rule = 7

        return TicketResult(
            ticket_id=ticket_id,
            cleaned_text=cleaned_text,
            request_type=request_type,
            request_confidence=request_confidence,
            product_area=product_area,
            product_confidence=product_confidence,
            retrieved_docs=retrieved_docs,
            decision=decision,
            reason=reason,
            triggered_rule=triggered_rule,
            similarity_score=float(decision_payload.get("similarity_score", 0.0)),
            keyword_overlap=float(decision_payload.get("keyword_overlap", 0.0)),
            domain_aligned=bool(decision_payload.get("domain_aligned", True)),
            decision_path=response_mode,
            response=response,
        )
    except Exception as err:
        return build_error_result(ticket_id, cleaned_text, err)


def run_pipeline() -> None:
    """Run end-to-end pipeline with per-ticket fault tolerance."""
    ensure_directories()
    initialize_log()
    print_banner()

    if not os.path.exists(TICKETS_CSV_PATH):
        raise FileNotFoundError(
            f"Ticket file not found: {TICKETS_CSV_PATH}. Place support_tickets.csv in data/."
        )

    try:
        corpus = scrape_or_load_corpus()
        retriever = SupportDocRetriever(corpus)
    except Exception as err:
        print(f"Warning: document retriever unavailable; tickets will escalate. {err}")
        retriever = EmptyRetriever()

    ticket_gen, mapping = load_tickets(TICKETS_CSV_PATH)
    print(
        "Detected columns -> "
        f"ticket_id: {mapping['ticket_id_column']} | issue_text: {mapping['issue_text_column']}"
    )
    tickets = list(ticket_gen)
    total_tickets = len(tickets)

    answered = 0
    escalated = 0
    product_counter: Counter[str] = Counter()

    output_fh, output_path = open_output_csv()

    with output_fh:
        writer = csv.DictWriter(
            output_fh,
            fieldnames=OUTPUT_FIELDS,
        )
        writer.writeheader()

        for ticket in tqdm(tickets, desc="Processing tickets", unit="ticket"):
            result = process_ticket(ticket, retriever)
            product_counter[result.product_area] += 1

            if result.decision == "ANSWER":
                answered += 1
            else:
                escalated += 1

            safe_log_ticket(
                ticket_id=result.ticket_id,
                cleaned_text=result.cleaned_text,
                request_type_confidence=result.request_confidence,
                request_type=result.request_type,
                product_area=result.product_area,
                product_confidence=result.product_confidence,
                retrieved_docs=result.retrieved_docs,
                decision=result.decision,
                reason=result.reason,
                triggered_rule=result.triggered_rule,
                similarity_score=result.similarity_score,
                keyword_overlap=result.keyword_overlap,
                domain_aligned=result.domain_aligned,
                decision_path=result.decision_path,
                response=result.response,
            )

            writer.writerow(
                {
                    "ticket_id": result.ticket_id,
                    "request_type": result.request_type,
                    "product_area": result.product_area,
                    "decision": result.decision,
                    "response": result.response,
                }
            )

    answered_pct = (answered / total_tickets * 100.0) if total_tickets else 0.0
    escalated_pct = (escalated / total_tickets * 100.0) if total_tickets else 0.0
    print("\n+---------------------------------+")
    print(f"| Total Tickets    : {total_tickets:<12}|")
    print(f"| Answered         : {answered} ({answered_pct:.0f}%)     |")
    print(f"| Escalated        : {escalated} ({escalated_pct:.0f}%)     |")
    print(f"| HackerRank Issues: {product_counter.get('HackerRank', 0):<12}|")
    print(f"| Claude Issues    : {product_counter.get('Claude', 0):<12}|")
    print(f"| Visa Issues      : {product_counter.get('Visa', 0):<12}|")
    print(f"| General Issues   : {product_counter.get('General', 0):<12}|")
    print("+---------------------------------+")
    print(f"Results CSV        : {output_path}")


if __name__ == "__main__":
    run_pipeline()
