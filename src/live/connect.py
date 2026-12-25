"""Read a business's own table from an uploaded file or a shared Google Sheet."""

import io
import re
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

MAX_BYTES = 25_000_000
SHEET_ID = re.compile(r"^/spreadsheets/(?:u/\d+/)?d/([A-Za-z0-9_-]{20,})(?:/|$)")


class DataProblem(ValueError):
    """A problem the user can fix. The message is shown in the app as it is."""


def sheet_csv_url(link: str) -> str:
    """Turn a normal Google Sheets link into its CSV export address.

    Only docs.google.com is accepted, so the app cannot be used to fetch arbitrary addresses.
    """
    parts = urllib.parse.urlsplit(link.strip())
    match = SHEET_ID.match(parts.path)
    if parts.scheme != "https" or parts.netloc != "docs.google.com" or not match:
        raise DataProblem(
            "This is not a Google Sheets link. It should start with https://docs.google.com/spreadsheets/d/"
        )
    tab = re.search(r"gid=(\d+)", f"{parts.query}&{parts.fragment}")
    address = f"https://docs.google.com/spreadsheets/d/{match[1]}/export?format=csv"
    # Links from the Share button name no tab. Google then exports the first one, whatever its number.
    return f"{address}&gid={tab[1]}" if tab else address


class _GoogleOnlyRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        host = target.hostname or ""
        if target.scheme != "https" or not (host == "docs.google.com" or host.endswith(".googleusercontent.com")):
            raise DataProblem(
                "Google asked for a sign-in, so the sheet is private. In the sheet, choose Share, then "
                "'Anyone with the link' as Viewer."
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_sheet(link: str) -> pd.DataFrame:
    opener = urllib.request.build_opener(_GoogleOnlyRedirects)
    try:
        with opener.open(sheet_csv_url(link), timeout=20) as response:
            content = response.read(MAX_BYTES + 1)
            kind = response.headers.get_content_type()
    except urllib.error.HTTPError as error:
        raise DataProblem(
            f"Google could not open this sheet (error {error.code}). Check the link and that it is shared."
        ) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise DataProblem("Google Sheets could not be reached. Try again in a minute.") from error
    if kind == "text/html":
        raise DataProblem(
            "Google returned a web page instead of data. Check that the sheet is shared with anyone who has the link."
        )
    return read_file(content, "sheet.csv")


def read_file(content: bytes, name: str) -> pd.DataFrame:
    if len(content) > MAX_BYTES:
        raise DataProblem("The file is larger than 25 MB. Export a shorter period, such as the last two years.")
    try:
        if name.lower().endswith(".xlsx"):
            table = pd.read_excel(io.BytesIO(content), dtype=object)
        else:
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = content.decode("cp1252", errors="replace")
            table = pd.read_csv(io.StringIO(text), dtype=object, sep=None, engine="python")
    except Exception as error:
        raise DataProblem(
            "The file could not be read. Save it as a CSV or .xlsx file with column names in the first row."
        ) from error
    table = table.dropna(how="all").dropna(axis=1, how="all")
    table.columns = [str(column).strip() for column in table.columns]
    if table.empty or len(table.columns) < 2:
        raise DataProblem("No table was found. The first row should hold column names, with data below it.")
    return table
