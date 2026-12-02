"""按原始分包索引公共 CSV 的字节偏移。"""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from src.data.ali_ccp import FIELD_IDS, parse_common

SOURCES = ("train", "test")


def file_identity(path: Path) -> tuple:
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def _index_source(db: sqlite3.Connection, path: Path, source: str) -> int:
    identity = file_identity(path)
    offset, row_number = 0, 0
    batch = []
    with path.open("rb") as stream:
        for row_number, line in enumerate(stream, 1):
            key, separator, _ = line.partition(b",")
            if not key or not separator or not key.isascii():
                raise ValueError(f"{path.name}:{row_number}: invalid common_feature_id")
            batch.append((source, key.decode("ascii"), row_number, offset))
            offset += len(line)
            if len(batch) == 10_000:
                _insert(db, path, batch)
                batch.clear()
        _insert(db, path, batch)
    if row_number == 0 or file_identity(path) != identity:
        raise ValueError(f"{path.name}: empty or changed during indexing")
    db.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?)", (source, *identity, row_number))
    return row_number


def _insert(db: sqlite3.Connection, path: Path, batch: list) -> None:
    try:
        db.executemany("INSERT INTO common_keys VALUES (?, ?, ?, ?)", batch)
    except sqlite3.IntegrityError as error:
        # executemany 已插入冲突之前的行。重查行号后，由外层丢弃整个临时索引。
        for source, key, row, _ in batch:
            existing = db.execute(
                "SELECT row_number FROM common_keys WHERE source = ? AND key = ?", (source, key)
            ).fetchone()
            if existing and existing[0] != row:
                raise ValueError(
                    f"{path.name}:{row}: duplicate common_feature_id={key!r}, first at line {existing[0]}"
                ) from error
        raise


def build_common_index(raw_dir: Path, index_path: Path) -> dict[str, int]:
    """顺序扫描两张完整公共表，成功后才发布索引。"""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=index_path.parent) as temporary:
        staging = Path(temporary) / "common.sqlite3"
        with closing(sqlite3.connect(staging, isolation_level="IMMEDIATE")) as db, db:
            db.executescript("""
                CREATE TABLE sources (
                    source TEXT PRIMARY KEY, path TEXT, size INTEGER, mtime_ns INTEGER, row_count INTEGER
                ) WITHOUT ROWID;
                CREATE TABLE common_keys (
                    source TEXT, key TEXT, row_number INTEGER, byte_offset INTEGER,
                    PRIMARY KEY (source, key)
                ) WITHOUT ROWID;
            """)
            counts = {}
            for source in SOURCES:
                counts[source] = _index_source(db, raw_dir / f"common_features_{source}.csv", source)
                print(f"{source}: indexed {counts[source]:,} common keys", flush=True)
        # 在同一文件系统发布完整文件。另一个进程已创建索引时保留现有文件。
        try:
            index_path.hardlink_to(staging)
        except FileExistsError:
            pass
    return counts


def open_common_index(index_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(index_path.resolve().as_uri() + "?mode=ro", uri=True)


def check_index_source(db: sqlite3.Connection, path: Path, source: str) -> int:
    entry = db.execute(
        "SELECT path, size, mtime_ns, row_count FROM sources WHERE source = ?", (source,)
    ).fetchone()
    if not entry or entry[:3] != file_identity(path):
        raise ValueError(f"{path.name}: index belongs to a different source; use a fresh --index path")
    return entry[3]


def read_common_at(stream, path: Path, row_number: int, offset: int, key: str):
    stream.seek(offset)
    try:
        common = parse_common(stream.readline())
        if common.common_id != key:
            raise ValueError(f"expected common_feature_id={key!r}, got {common.common_id!r}")
        unknown = set(common.features).difference(FIELD_IDS)
        if unknown:
            raise ValueError(f"unknown feature fields: {sorted(unknown)}")
    except ValueError as error:
        raise ValueError(f"{path.name}:{row_number}: {error}") from error
    return common
