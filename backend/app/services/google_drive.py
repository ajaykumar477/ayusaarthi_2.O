"""
Google Drive API v3 service.

Handles authentication (OAuth or service account), recursive file discovery,
file download, and Google Workspace document export.
"""
import io
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Google API scopes — read-only access to Drive files
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# Fields to request from the Drive API
FILE_FIELDS = (
    "id, name, mimeType, modifiedTime, md5Checksum, size, trashed, "
    "parents, webViewLink"
)


@dataclass
class DriveFile:
    """Metadata for a discovered Google Drive file."""
    file_id: str
    name: str
    mime_type: str
    modified_time: str = ""
    md5_checksum: str = ""
    size: int = 0
    trashed: bool = False
    parents: list[str] = field(default_factory=list)
    web_view_link: str = ""
    folder_path: str = ""
    ignored: bool = False


class GoogleDriveService:
    """
    Wraps Google Drive API v3.

    Supports OAuth2 (personal Drive) and service account auth.
    """

    def __init__(self):
        self._service = None

    # ------------------------------------------------------------------
    #  Authentication
    # ------------------------------------------------------------------

    def _build_service(self):
        """Build and cache the Google Drive API service."""
        if self._service is not None:
            return self._service

        from googleapiclient.discovery import build

        creds = self._get_credentials()
        self._service = build("drive", "v3", credentials=creds)
        logger.info("Google Drive API service initialized")
        return self._service

    def _get_credentials(self):
        """Load credentials without an interactive OAuth flow in the deployed service.

        Production deployments should use GOOGLE_SERVICE_ACCOUNT_JSON or
        GOOGLE_SERVICE_ACCOUNT_FILE. OAuth is supported only when explicitly selected
        with GOOGLE_DRIVE_AUTH_MODE=oauth (best suited to local development).
        """
        mode = (settings.google_drive_auth_mode or "auto").strip().lower()
        if mode not in {"auto", "service_account", "oauth"}:
            raise RuntimeError("GOOGLE_DRIVE_AUTH_MODE must be 'auto', 'service_account' or 'oauth'")

        raw_json = settings.google_service_account_json.strip()
        sa_file = settings.google_service_account_file.strip()
        if mode in {"auto", "service_account"} and (raw_json or (sa_file and Path(sa_file).is_file())):
            import json
            from google.oauth2 import service_account
            try:
                if raw_json:
                    info = json.loads(raw_json)
                    credentials = service_account.Credentials.from_service_account_info(
                        info, scopes=SCOPES
                    )
                    logger.info("Google Drive service-account authentication configured (%s)", info.get("client_email", "email unavailable"))
                    return credentials
                credentials = service_account.Credentials.from_service_account_file(
                    sa_file, scopes=SCOPES
                )
                logger.info("Google Drive service-account authentication configured from file")
                return credentials
            except (ValueError, TypeError, KeyError) as exc:
                raise RuntimeError("GOOGLE_SERVICE_ACCOUNT_JSON is not valid service-account JSON") from exc

        if mode == "service_account" or (mode == "auto" and settings.app_env.lower() == "production"):
            raise RuntimeError(
                "Google Drive service-account authentication is required for this environment, but no credentials were found. "
                "Set GOOGLE_SERVICE_ACCOUNT_JSON in the hosting dashboard, or set "
                "GOOGLE_SERVICE_ACCOUNT_FILE to a valid file path. Share the monitored Drive folder "
                "with the service account's client_email using at least Viewer access."
            )

        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from google.auth.transport.requests import Request

        token_path = Path(settings.google_token_file)
        creds = None
        if token_path.is_file():
            creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                creds_file = settings.google_credentials_file
                if not Path(creds_file).is_file():
                    raise FileNotFoundError(
                        f"Google OAuth credentials file not found: {creds_file}. "
                        "OAuth is intended for local setup; use a service account for Render."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(creds_file, SCOPES)
                creds = flow.run_local_server(port=0)
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(creds.to_json(), encoding="utf-8")
            logger.info("Google OAuth token saved to %s", token_path)
        return creds

    @property
    def service(self):
        return self._build_service()

    # ------------------------------------------------------------------
    #  File discovery
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_ignored_folder_ids(value: str) -> set[str]:
        """Parse folder IDs or pasted Google Drive folder URLs."""
        ignored_ids: set[str] = set()
        for entry in re.split(r"[,;\r\n]+", value or ""):
            candidate = entry.strip().strip("\"'")
            if not candidate:
                continue
            match = re.search(r"/folders/([A-Za-z0-9_-]+)", candidate)
            ignored_ids.add(match.group(1) if match else candidate)
        return ignored_ids

    def discover_files(
        self,
        root_folder_id: str | None = None,
    ) -> list[DriveFile]:
        """
        Recursively discover all non-trashed files under root_folder_id.
        Returns a flat list of DriveFile objects with folder_path populated.
        """
        root_id = root_folder_id or settings.google_drive_root_folder_id
        if not root_id:
            raise ValueError("GOOGLE_DRIVE_ROOT_FOLDER_ID is not configured")

        all_files: list[DriveFile] = []
        ignored_ids = self._parse_ignored_folder_ids(settings.google_drive_ignored_folder_ids)
        logger.info("Ignoring %d configured Google Drive folder(s)", len(ignored_ids))
        self._discover_recursive(root_id, "", all_files, ignored_ids)
        logger.info("Discovered %d files under root folder %s", len(all_files), root_id)
        return all_files

    def _discover_recursive(
        self,
        folder_id: str,
        current_path: str,
        accumulator: list[DriveFile],
        ignored_folder_ids: set[str],
        inherited_ignored: bool = False,
    ) -> None:
        """Walk a folder tree, collecting files and descending into subfolders."""
        page_token = None
        retry_count = 0
        while True:
            try:
                response = self.service.files().list(
                    q=f"'{folder_id}' in parents and trashed = false",
                    fields=f"nextPageToken, files({FILE_FIELDS})",
                    pageSize=100,
                    pageToken=page_token,
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                ).execute()
            except Exception as exc:
                logger.error("Drive API error listing folder %s: %s", folder_id, exc)
                if retry_count >= 2:
                    raise RuntimeError(
                        f"Unable to list Google Drive folder {folder_id} after "
                        f"{retry_count + 1} attempts"
                    ) from exc
                retry_count += 1
                self._handle_api_error(exc)
                continue

            retry_count = 0

            for item in response.get("files", []):
                mime = item.get("mimeType", "")
                file_id = item["id"]

                if mime == "application/vnd.google-apps.folder":
                    subfolder_path = f"{current_path}/{item['name']}" if current_path else item["name"]
                    is_ignored = inherited_ignored or file_id in ignored_folder_ids
                    if is_ignored:
                        logger.info("Ignoring Google Drive folder %s (%s)", item["name"], file_id)
                    self._discover_recursive(
                        file_id,
                        subfolder_path,
                        accumulator,
                        ignored_folder_ids,
                        is_ignored,
                    )
                else:
                    df = DriveFile(
                        file_id=file_id,
                        name=item.get("name", ""),
                        mime_type=mime,
                        modified_time=item.get("modifiedTime", ""),
                        md5_checksum=item.get("md5Checksum", ""),
                        size=int(item.get("size", 0) or 0),
                        trashed=item.get("trashed", False),
                        parents=item.get("parents", []),
                        web_view_link=item.get("webViewLink", ""),
                        folder_path=current_path,
                        ignored=inherited_ignored,
                    )
                    accumulator.append(df)
                    logger.debug("Discovered: %s (%s) at %s", df.name, df.mime_type, current_path)

            page_token = response.get("nextPageToken")
            if not page_token:
                break

    # ------------------------------------------------------------------
    #  File download / export
    # ------------------------------------------------------------------

    def download_file(self, file_id: str, mime_type: str) -> tuple[bytes, str]:
        """
        Download a file's content from Google Drive.

        For Google Workspace files (Docs, Sheets, Slides), exports to a
        compatible format. Returns (content_bytes, effective_filename_suffix).
        """
        from backend.app.services.ingestion import GOOGLE_EXPORT_MAP

        if mime_type in GOOGLE_EXPORT_MAP:
            export_mime, suffix = GOOGLE_EXPORT_MAP[mime_type]
            return self._export_file(file_id, export_mime), suffix

        # Binary download
        from googleapiclient.http import MediaIoBaseDownload
        request = self.service.files().get_media(fileId=file_id)
        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buffer.getvalue(), ""

    def _export_file(self, file_id: str, export_mime: str) -> bytes:
        """Export a Google Workspace file to the specified MIME type."""
        from googleapiclient.http import MediaIoBaseDownload
        request = self.service.files().export_media(fileId=file_id, mimeType=export_mime)
        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buffer.getvalue()

    # ------------------------------------------------------------------
    #  Error handling
    # ------------------------------------------------------------------

    def _handle_api_error(self, exc: Exception, max_retries: int = 3) -> None:
        """Handle rate limits and transient errors with exponential backoff."""
        from googleapiclient.errors import HttpError
        if isinstance(exc, HttpError):
            status = exc.resp.status
            if status == 403 and "rateLimitExceeded" in str(exc):
                for attempt in range(max_retries):
                    wait = 2 ** (attempt + 1)
                    logger.warning("Rate limited by Drive API, waiting %ds (attempt %d)", wait, attempt + 1)
                    time.sleep(wait)
                    return
            if status in (500, 502, 503):
                time.sleep(5)
                return
        raise exc
