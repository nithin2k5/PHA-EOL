"""Central MySQL access for the EOL Tester.

Every console goes through here for its connection settings and for the
schema, so the table definitions live in one place instead of being
repeated - and contradicted - across modules.

Typical use:

    import db

    conn = db.connect()
    cursor = conn.cursor()

Call init_database() once at start-up to create the database and any
missing tables. Existing tables are only altered to add the columns listed
in ADDED_COLUMNS.
"""

import threading

import mysql.connector
from mysql.connector import errors, pooling

HOST = 'localhost'
PORT = 3306
USER = 'root'
PASSWORD = '12345'
DATABASE = 'EOL'


def get_config(**overrides):
    """Connection settings as a dict, for code that wants to keep its own copy."""
    config = {
        'host': HOST,
        'port': PORT,
        'user': USER,
        'password': PASSWORD,
        'database': DATABASE,
        # The driver's own Python code, not its C extension: on the line PC
        # the C extension crashes the whole program while connecting
        'use_pure': True,
    }
    config.update(overrides)
    return config


# Opening a MySQL connection takes about 100 ms with the pure Python driver,
# and the consoles open one for every query, many of them on the window's
# thread. A small pool keeps a few open; close() hands one back to the pool
# instead of closing it, and the pool reconnects one the server has dropped.
POOL_SIZE = 4
CONNECTION_TIMEOUT = 5

_pool = None
_pool_lock = threading.Lock()


def _pooled_connection():
    """A connection from the pool, or None when the pool has none free."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = pooling.MySQLConnectionPool(
                pool_name='eol', pool_size=POOL_SIZE, pool_reset_session=True,
                **get_config(connection_timeout=CONNECTION_TIMEOUT))
    try:
        return _pool.get_connection()
    except errors.PoolError:
        return None


def warm_pool():
    """Open the pool's connections ahead of the first query."""
    try:
        conn = _pooled_connection()
        if conn is not None:
            conn.close()
    except mysql.connector.Error as err:
        print(f"Database pool could not be opened: {err}")


def connect(**overrides):
    """Open a connection. Extra keyword arguments are passed to the driver.

    Without them the connection comes from the shared pool; call close() on
    it as usual to give it back.
    """
    if not overrides or set(overrides) == {'connection_timeout'}:
        conn = _pooled_connection()
        if conn is not None:
            return conn
        overrides.setdefault('connection_timeout', CONNECTION_TIMEOUT)
    return mysql.connector.connect(**get_config(**overrides))


def connect_server(**overrides):
    """Open a connection to the server without selecting a database."""
    config = get_config(**overrides)
    config.pop('database', None)
    return mysql.connector.connect(**config)


# Table definitions, created in order so the foreign key below resolves.
SCHEMA = [
    ("EMPLOYEE_INFO", """
        CREATE TABLE IF NOT EXISTS EMPLOYEE_INFO (
            ID INT AUTO_INCREMENT PRIMARY KEY,
            EMPLOYEE_FULL_NAME VARCHAR(255),
            EMPLOYEE_NUMBER VARCHAR(50) UNIQUE,
            PASSWORD VARCHAR(255),
            DESIGNATION VARCHAR(100),
            DEPARTMENT VARCHAR(100),
            MOBILE_NUMBER VARCHAR(20),
            MACHINE_ID VARCHAR(100),
            IS_ACTIVE BOOLEAN DEFAULT TRUE,
            CREATED_DATE TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """),

    ("TBL_MODEL_MASTER", """
        CREATE TABLE IF NOT EXISTS TBL_MODEL_MASTER (
            ID INT AUTO_INCREMENT PRIMARY KEY,
            MM_PART_NUMBER VARCHAR(255) UNIQUE,
            MM_MODEL_NAME VARCHAR(255),
            MM_ALC_CODE VARCHAR(255),
            MM_PLC_ADDRESS VARCHAR(255),
            MM_BARCODE_LABEL_CODE VARCHAR(255),
            MM_IMAGE_PATH VARCHAR(255),
            MM_VENDOR_CODE VARCHAR(255),
            MM_EO_NUMBER VARCHAR(255),
            MM_SPECIAL_DATA VARCHAR(255),
            MM_INITIAL_ID VARCHAR(255),
            MM_SUPPLIER_SECTION VARCHAR(255),
            MM_CREATED_BY VARCHAR(255),
            MM_CREATED_DATE DATETIME,
            MM_STATUS TINYINT(1),
            MM_MODIFIED_BY VARCHAR(255),
            MM_MODIFIED_DATE DATETIME,
            MM_LABEL_POSITIONS JSON,
            MM_LABEL_COORDINATES JSON
        )
    """),

    ("TBL_MODEL_SPECIFICATION", """
        CREATE TABLE IF NOT EXISTS TBL_MODEL_SPECIFICATION (
            ID INT AUTO_INCREMENT PRIMARY KEY,
            MS_PART_NUMBER VARCHAR(255),
            MS_DESCRIPTION VARCHAR(255),
            MS_DEVICE VARCHAR(255),
            MS_UNIT VARCHAR(255),
            MS_MASTER_MIN VARCHAR(255),
            MS_MASTER_MAX VARCHAR(255),
            MS_NORMAL_MIN VARCHAR(255),
            MS_NORMAL_MAX VARCHAR(255),
            MS_CREATED_DATE TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (MS_PART_NUMBER)
                REFERENCES TBL_MODEL_MASTER(MM_PART_NUMBER) ON DELETE CASCADE
        )
    """),

    ("TBL_MODEL_LABEL_DETAILS", """
        CREATE TABLE IF NOT EXISTS TBL_MODEL_LABEL_DETAILS (
            MLD_ID INT AUTO_INCREMENT PRIMARY KEY,
            MLD_PART_NUMBER VARCHAR(100) NOT NULL,
            MLD_LABEL_ID VARCHAR(50) NOT NULL,
            MLD_ON_STATUS VARCHAR(100),
            MLD_OFF_STATUS VARCHAR(100),
            MLD_X INT DEFAULT 0,
            MLD_Y INT DEFAULT 0,
            MLD_FONT VARCHAR(100) DEFAULT 'Arial, 12pt',
            MLD_CREATED_DATE TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """),

    ("TBL_TEST_RESULTS", """
        CREATE TABLE IF NOT EXISTS TBL_TEST_RESULTS (
            ID INT AUTO_INCREMENT PRIMARY KEY,
            LOT_NUMBER VARCHAR(50),
            PART_NUMBER VARCHAR(100),
            L1 DECIMAL(10,3),
            L2 DECIMAL(10,3),
            L3 DECIMAL(10,3),
            L4 DECIMAL(10,3),
            P1 DECIMAL(10,3),
            P2 DECIMAL(10,3),
            P3 DECIMAL(10,3),
            P4 DECIMAL(10,3),
            CAM1 VARCHAR(20),
            CAM2 VARCHAR(20),
            RESULT VARCHAR(10),
            SCAN_RESULT VARCHAR(10),
            CREATED_BY VARCHAR(50),
            EMP_CODE VARCHAR(50),
            SPEC_DATA TEXT,
            CREATED_DATE TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            CAM1_IMAGE VARCHAR(255),
            CAM2_IMAGE VARCHAR(255)
        )
    """),

    ("TBL_TEST_DATA", """
        CREATE TABLE IF NOT EXISTS TBL_TEST_DATA (
            ID INT AUTO_INCREMENT PRIMARY KEY,
            TD_MACHINE_ID VARCHAR(50),
            TD_PART_NUMBER VARCHAR(100),
            TD_LOT_NUMBER VARCHAR(50),
            TD_TRACEABILITY_CODE VARCHAR(100),
            TD_RECORD_DATE DATE,
            TD_DATETIME DATETIME,
            L1 DECIMAL(10,3),
            L2 DECIMAL(10,3),
            L3 DECIMAL(10,3),
            L4 DECIMAL(10,3),
            P1 DECIMAL(10,3),
            P2 DECIMAL(10,3),
            P3 DECIMAL(10,3),
            P4 DECIMAL(10,3),
            CAM1 VARCHAR(20),
            CAM2 VARCHAR(20),
            CAM1_IMAGE VARCHAR(255),
            CAM2_IMAGE VARCHAR(255),
            TD_OVERALL_STATUS VARCHAR(10),
            TD_EMP_CODE VARCHAR(50),
            TD_BARCODE_SCAN_RESULT VARCHAR(10),
            TD_CREATED_DATE TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """),

    ("TBL_PART_RUNNING_SERIAL", """
        CREATE TABLE IF NOT EXISTS TBL_PART_RUNNING_SERIAL (
            PRS_ID INT AUTO_INCREMENT PRIMARY KEY,
            PART_NUMBER VARCHAR(100) NOT NULL,
            TEST_DAY_DATE DATE NOT NULL,
            TEST_DAY_LAST_DATE_TIME DATETIME,
            TRACEABILITY_CODE VARCHAR(100),
            RUNNING_LOT_NUMBER VARCHAR(50),
            PRS_CREATED_DATE TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE KEY unique_part_date (PART_NUMBER, TEST_DAY_DATE)
        )
    """),

    ("TBL_LOT_SEQUENCE", """
        CREATE TABLE IF NOT EXISTS TBL_LOT_SEQUENCE (
            ID INT AUTO_INCREMENT PRIMARY KEY,
            DATE_STR VARCHAR(6) NOT NULL,
            MACHINE_DIGIT VARCHAR(1) NOT NULL,
            LAST_INCREMENT INT DEFAULT 0,
            CREATED_DATE TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UPDATED_DATE TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            UNIQUE KEY unique_date_machine (DATE_STR, MACHINE_DIGIT)
        )
    """),

    # Each part's OK cables, counted into lots. A lot is OPEN while it fills,
    # FULL once it reaches its size, PARTIAL if the part was released first.
    ("TBL_PART_LOT", """
        CREATE TABLE IF NOT EXISTS TBL_PART_LOT (
            ID INT AUTO_INCREMENT PRIMARY KEY,
            LT_PART_NUMBER VARCHAR(100) NOT NULL,
            LT_LOT_NUMBER INT NOT NULL,
            LT_LOT_SIZE INT,
            LT_OK_COUNT INT NOT NULL DEFAULT 0,
            LT_START_TRACE_CODE VARCHAR(100),
            LT_LAST_TRACE_CODE VARCHAR(100),
            LT_STATUS VARCHAR(10) NOT NULL DEFAULT 'OPEN',
            LT_START_DATETIME DATETIME,
            LT_END_DATETIME DATETIME,
            UNIQUE KEY unique_part_lot (LT_PART_NUMBER, LT_LOT_NUMBER)
        )
    """),

    # Who did what on the Test console: logins, part loads, saved tests,
    # NG cable checks and label scans.
    ("TBL_OPERATOR_LOG", """
        CREATE TABLE IF NOT EXISTS TBL_OPERATOR_LOG (
            ID INT AUTO_INCREMENT PRIMARY KEY,
            OL_DATETIME DATETIME NOT NULL,
            OL_MACHINE_ID VARCHAR(50),
            OL_EMPLOYEE_CODE VARCHAR(50),
            OL_ACTION VARCHAR(50) NOT NULL,
            OL_DESCRIPTION VARCHAR(500),
            OL_PART_NUMBER VARCHAR(100),
            KEY idx_operator_log_datetime (OL_DATETIME)
        )
    """),

    # Each camera's picture of a test, compressed (WebP, or JPEG). In a table of their own, so
    # reading test records never drags the pictures along.
    ("TBL_TEST_IMAGES", """
        CREATE TABLE IF NOT EXISTS TBL_TEST_IMAGES (
            TI_RESULT_ID INT NOT NULL,
            TI_CAMERA VARCHAR(10) NOT NULL,
            TI_IMAGE MEDIUMBLOB NOT NULL,
            TI_CREATED_DATE TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (TI_RESULT_ID, TI_CAMERA),
            KEY idx_test_images_created (TI_CREATED_DATE)
        )
    """),
]


# Columns added to a table after it was first created. CREATE TABLE IF NOT
# EXISTS leaves an existing table as it is, so init_database adds these to
# databases made before them: (table, column, definition).
ADDED_COLUMNS = [
    ("TBL_TEST_DATA", "CAM2", "VARCHAR(20) AFTER CAM1"),
    ("TBL_TEST_RESULTS", "CAM2", "VARCHAR(20) AFTER P4"),
    # Where each camera's picture of the test is kept, under vision_captures
    ("TBL_TEST_DATA", "CAM1_IMAGE", "VARCHAR(255) AFTER CAM2"),
    ("TBL_TEST_DATA", "CAM2_IMAGE", "VARCHAR(255) AFTER CAM1_IMAGE"),
    ("TBL_TEST_RESULTS", "CAM1", "VARCHAR(20) AFTER P4"),
    ("TBL_TEST_RESULTS", "CAM1_IMAGE", "VARCHAR(255)"),
    ("TBL_TEST_RESULTS", "CAM2_IMAGE", "VARCHAR(255)"),
]


def add_missing_columns(cursor):
    """Add any of ADDED_COLUMNS that an existing table is missing."""
    for table, column, definition in ADDED_COLUMNS:
        cursor.execute(
            "SELECT COUNT(*) FROM information_schema.COLUMNS "
            "WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND COLUMN_NAME = %s",
            (DATABASE, table, column))
        if cursor.fetchone()[0] == 0:
            cursor.execute(f"ALTER TABLE `{table}` ADD COLUMN `{column}` {definition}")


def ensure_database():
    """Create the schema's database if the server does not have it yet."""
    conn = connect_server()
    try:
        cursor = conn.cursor()
        cursor.execute("CREATE DATABASE IF NOT EXISTS `" + DATABASE + "`")
        cursor.close()
    finally:
        conn.close()


def init_database(raise_on_error=False):
    """Create the database and any missing tables. Returns True on success."""
    try:
        ensure_database()

        conn = mysql.connector.connect(**get_config())
        try:
            cursor = conn.cursor()
            for name, statement in SCHEMA:
                cursor.execute(statement)
            add_missing_columns(cursor)
            conn.commit()
            cursor.close()
        finally:
            conn.close()
        # Open the pool's connections now, off the window's thread, so the
        # first page to query does not wait for them
        threading.Thread(target=warm_pool, daemon=True).start()
        return True

    except mysql.connector.Error as err:
        print(f"Database initialization error: {err}")
        if raise_on_error:
            raise
        return False


def save_test_image(result_id, camera, picture):
    """Store the picture `camera` ("CAM1" or "CAM2") took of the test whose
    TBL_TEST_RESULTS row is `result_id`: a compressed picture's bytes."""
    conn = connect()
    try:
        cursor = conn.cursor()
        cursor.execute("REPLACE INTO TBL_TEST_IMAGES (TI_RESULT_ID, TI_CAMERA, TI_IMAGE) "
                       "VALUES (%s, %s, %s)", (result_id, camera, picture))
        conn.commit()
        cursor.close()
    finally:
        conn.close()


def load_test_image(result_id, camera):
    """The bytes stored by save_test_image, or None if there is none."""
    conn = connect()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT TI_IMAGE FROM TBL_TEST_IMAGES "
                       "WHERE TI_RESULT_ID = %s AND TI_CAMERA = %s", (result_id, camera))
        row = cursor.fetchone()
        cursor.close()
        return bytes(row[0]) if row else None
    finally:
        conn.close()


def table_names():
    """Names of the tables this module manages."""
    return [name for name, _ in SCHEMA]


if __name__ == '__main__':
    print(f"Initializing {USER}@{HOST}:{PORT}/{DATABASE} ...")
    if init_database(raise_on_error=True):
        print("Tables ready:")
        for name in table_names():
            print(f"  - {name}")
