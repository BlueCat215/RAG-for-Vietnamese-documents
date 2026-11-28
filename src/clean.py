"""Text cleaning and normalization utilities for Vietnamese documents."""

import re
import unicodedata


def normalize_unicode_nfc(text: str) -> str:
    """Normalize text string to Unicode NFC format."""
    if not text:
        return ""
    return unicodedata.normalize("NFC", text)


def remove_control_characters(text: str) -> str:
    """Strip non-printable control characters, zero-width spaces, and soft hyphens."""
    if not text:
        return ""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    return text.replace("\u200b", "").replace("\ufeff", "").replace("\xad", "")


def clean_repeated_spaces(text: str) -> str:
    """Normalize consecutive whitespace within each line while preserving line breaks."""
    lines = text.split("\n")
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in lines]
    return "\n".join(cleaned_lines)


def fix_broken_linebreaks(text: str) -> str:
    """
    Merge wrapped lines broken mid-sentence during PDF text extraction.
    Lines are not merged if they end with punctuation, start a new structural header,
    or represent markdown table rows / bullet items.
    """
    lines = text.split("\n")
    if not lines:
        return ""

    merged_lines = []
    buffer = ""

    header_pattern = re.compile(
        r"^(Chương|Điều|Mục|Phần|\d+\.|\([a-zđ\d]+\)|[a-zđ]\))\s+",
        re.IGNORECASE,
    )

    for line in lines:
        line_str = line.strip()
        if not line_str:
            if buffer:
                merged_lines.append(buffer)
                buffer = ""
            continue

        if not buffer:
            buffer = line_str
        else:
            is_table = buffer.startswith("|") or line_str.startswith("|")
            is_bullet = buffer.startswith(("-", "*", "•")) or line_str.startswith(("-", "*", "•"))
            ends_with_punct = buffer[-1] in ".:;?!"
            is_new_section = bool(header_pattern.match(line_str))

            if not ends_with_punct and not is_new_section and not is_table and not is_bullet:
                buffer = f"{buffer} {line_str}"
            else:
                merged_lines.append(buffer)
                buffer = line_str

    if buffer:
        merged_lines.append(buffer)

    return "\n".join(merged_lines)


def clean_vietnamese_text(text: str) -> str:
    """Run full cleaning pipeline: NFC normalization, control char removal, linebreak and space fixes."""
    if not text:
        return ""
    text = normalize_unicode_nfc(text)
    text = remove_control_characters(text)
    text = fix_broken_linebreaks(text)
    text = clean_repeated_spaces(text)
    return text.strip()
