"""Test parts for the Model Settings page.

    python seed.py           add the test parts (replacing any left from before)
    python seed.py --clean   remove them again

Three parts, each exercising a different side of the page:

    SEED-1001  full part: image, 6 labels placed with ON/OFF text, all 8 devices
    SEED-1002  image, 3 labels placed, 4 devices
    SEED-1003  no image, no labels, a single device

Every part number starts SEED-, and only those rows are ever touched, so
real parts in the same database are safe. The part images are drawn into
seed_images/ beside this file.

The PLC address and barcode lists are machine data files. If either is
missing, a sample one is written so the drop-downs have something to offer;
an existing file is never changed.
"""

import json
import os
import sys
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont

import data_files
import db

PREFIX = 'SEED-'
CREATED_BY = 'SEED'
HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(HERE, 'seed_images')

# The size the page and the Test console show part images at
IMAGE_SIZE = (750, 450)

# Written only when the machine has no file of its own
SAMPLE_PLC_ADDRESSES = 'M0100,M0101,M0102,M0103,M0104,M0105'
SAMPLE_BARCODE_FILES = 'NO-LABEL,LABEL-A,LABEL-B'

# (description, device, unit, master min, master max, normal min, normal max)
LOAD_SPECS = [
    ('PULL LOAD 1', 'L1', 'KN', '4.5', '55', '5', '50'),
    ('PULL LOAD 2', 'L2', 'KN', '4.5', '55', '5', '50'),
    ('PUSH LOAD 1', 'L3', 'KN', '1.8', '22', '2', '20'),
    ('PUSH LOAD 2', 'L4', 'KN', '1.8', '22', '2', '20'),
]
STROKE_SPECS = [
    ('STROKE 1', 'P1', 'MM', '-2.5', '2.5', '-2', '2'),
    ('STROKE 2', 'P2', 'MM', '-2.5', '2.5', '-2', '2'),
    ('FREE PLAY', 'P3', 'MM', '0', '1.2', '0', '1'),
    ('RETURN GAP', 'P4', 'MM', '0', '0.6', '0', '0.5'),
]

PARTS = [
    {
        'part_number': 'SEED-1001',
        'model_name': 'SEED CABLE ASSY FRONT LH',
        'alc_code': 'SD01',
        'plc_address': 'M0100',
        'barcode': 'NO-LABEL',
        'vendor_code': 'V1001',
        'eo_number': 'EO-24-001',
        'special_data': 'TEST ONLY',
        'initial_id': 'A',
        'supplier': 'SEED SUPPLIER 1',
        'image': True,
        # label number: (x, y, ON text, OFF text)
        'labels': {
            1: (60, 60, 'CLAMP ON', 'CLAMP OFF'),
            2: (250, 60, 'PIN IN', 'PIN OUT'),
            3: (440, 60, 'LOCKED', 'UNLOCKED'),
            4: (630, 60, 'DOOR SHUT', 'DOOR OPEN'),
            5: (150, 350, 'PART OK', 'NO PART'),
            6: (520, 350, 'HOME', 'NOT HOME'),
        },
        'specs': LOAD_SPECS + STROKE_SPECS,
    },
    {
        'part_number': 'SEED-1002',
        'model_name': 'SEED CABLE ASSY REAR RH',
        'alc_code': 'SD02',
        'plc_address': 'M0101',
        'barcode': 'NO-LABEL',
        'vendor_code': 'V1002',
        'eo_number': 'EO-24-002',
        'special_data': '',
        'initial_id': 'B',
        'supplier': 'SEED SUPPLIER 2',
        'image': True,
        'labels': {
            1: (100, 200, 'CLAMP ON', 'CLAMP OFF'),
            7: (340, 200, 'SENSOR ON', 'SENSOR OFF'),
            8: (580, 200, 'READY', 'NOT READY'),
        },
        'specs': LOAD_SPECS[:2] + STROKE_SPECS[:2],
    },
    {
        'part_number': 'SEED-1003',
        'model_name': 'SEED BRACKET (NO IMAGE)',
        'alc_code': 'SD03',
        'plc_address': 'M0102',
        'barcode': 'NO-LABEL',
        'vendor_code': '',
        'eo_number': '',
        'special_data': '',
        'initial_id': '',
        'supplier': '',
        'image': False,
        'labels': {},
        'specs': LOAD_SPECS[:1],
    },
]


def draw_image(part):
    """A plain drawing of a part, with its number on it, at the page's size."""
    os.makedirs(IMAGE_DIR, exist_ok=True)
    image = Image.new('RGB', IMAGE_SIZE, '#E8EEF4')
    pen = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype('arialbd.ttf', 28)
        small = ImageFont.truetype('arial.ttf', 18)
    except OSError:
        font = small = ImageFont.load_default()

    # A cable assembly: housing, cable run and end fittings
    pen.rectangle((60, 160, 300, 290), fill='#9AA7B4', outline='#3A4652', width=4)
    pen.line((300, 225, 600, 225), fill='#222222', width=12)
    pen.ellipse((590, 195, 650, 255), fill='#C9A227', outline='#3A4652', width=4)
    pen.rectangle((20, 205, 60, 245), fill='#5D6D7E', outline='#3A4652', width=3)

    pen.text((20, 15), part['part_number'], fill='#191970', font=font)
    pen.text((20, 410), part['model_name'], fill='#3A4652', font=small)

    path = os.path.join(IMAGE_DIR, f"{part['part_number']}.png")
    image.save(path)
    # Forward slashes, as the page's file picker stores them
    return path.replace('\\', '/')


def label_json(labels):
    """MM_LABEL_POSITIONS and MM_LABEL_COORDINATES, as the page writes them."""
    names, _problem = data_files.part_label_names()
    positions, coordinates = {}, {}
    for number, (x, y, on_text, off_text) in labels.items():
        key = str(number)
        positions[key] = {'position': 'placed', 'status': 'active'}
        coordinates[key] = {
            'x': float(x),
            'y': float(y),
            'text': names[f'L{number}'],
            'on_text': on_text,
            'off_text': off_text,
        }
    return json.dumps(positions), json.dumps(coordinates)


def ensure_data_file(name, sample):
    path = data_files.path(name)
    if os.path.exists(path):
        return
    with open(path, 'w') as f:
        f.write(sample)
    print(f"Wrote a sample {name} (none was there)")


def clean(cursor):
    """Delete the seeded parts and their images. Returns how many parts went."""
    cursor.execute("DELETE FROM TBL_MODEL_SPECIFICATION WHERE MS_PART_NUMBER LIKE %s",
                   (PREFIX + '%',))
    cursor.execute("DELETE FROM TBL_MODEL_MASTER WHERE MM_PART_NUMBER LIKE %s",
                   (PREFIX + '%',))
    removed = cursor.rowcount
    for part in PARTS:
        path = os.path.join(IMAGE_DIR, f"{part['part_number']}.png")
        if os.path.exists(path):
            os.remove(path)
    return removed


def taken_elsewhere(cursor, column, value):
    """The part outside the seed set already holding this value, if any."""
    cursor.execute(
        f"SELECT MM_PART_NUMBER FROM TBL_MODEL_MASTER "
        f"WHERE {column} = %s AND MM_PART_NUMBER NOT LIKE %s",
        (value, PREFIX + '%'))
    row = cursor.fetchone()
    return row[0] if row else None


def seed(cursor):
    # The page refuses two parts on one PLC address or one ALC code, so a
    # clash with a real part is reported rather than written.
    for part in PARTS:
        for column, key in (('MM_ALC_CODE', 'alc_code'), ('MM_PLC_ADDRESS', 'plc_address')):
            owner = taken_elsewhere(cursor, column, part[key])
            if owner:
                sys.exit(f"{part[key]} is already used by part {owner}; "
                         f"change it for {part['part_number']} in seed.py")

    clean(cursor)
    now = datetime.now()

    for part in PARTS:
        image_path = draw_image(part) if part['image'] else ''
        positions, coordinates = label_json(part['labels'])
        cursor.execute(
            """
            INSERT INTO TBL_MODEL_MASTER (
                MM_PART_NUMBER, MM_MODEL_NAME, MM_ALC_CODE, MM_PLC_ADDRESS,
                MM_BARCODE_LABEL_CODE, MM_IMAGE_PATH, MM_VENDOR_CODE, MM_EO_NUMBER,
                MM_SPECIAL_DATA, MM_INITIAL_ID, MM_SUPPLIER_SECTION, MM_CREATED_BY,
                MM_CREATED_DATE, MM_STATUS, MM_MODIFIED_BY, MM_MODIFIED_DATE,
                MM_LABEL_POSITIONS, MM_LABEL_COORDINATES
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (part['part_number'], part['model_name'], part['alc_code'],
             part['plc_address'], part['barcode'], image_path,
             part['vendor_code'], part['eo_number'], part['special_data'],
             part['initial_id'], part['supplier'], CREATED_BY, now, 1,
             CREATED_BY, now, positions, coordinates))

        for spec in part['specs']:
            cursor.execute(
                """
                INSERT INTO TBL_MODEL_SPECIFICATION
                (MS_PART_NUMBER, MS_DESCRIPTION, MS_DEVICE, MS_UNIT,
                 MS_MASTER_MIN, MS_MASTER_MAX, MS_NORMAL_MIN, MS_NORMAL_MAX)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (part['part_number'],) + spec)

        print(f"{part['part_number']}: {len(part['specs'])} specs, "
              f"{len(part['labels'])} labels, image {'yes' if image_path else 'no'}")


def main():
    if not db.init_database():
        sys.exit("Could not reach or set up the database; check .config")

    cleaning = '--clean' in sys.argv[1:]
    if not cleaning:
        ensure_data_file(data_files.PROGRAM_SELECTION_IN_PLC, SAMPLE_PLC_ADDRESSES)
        ensure_data_file(data_files.BARCODE_PRINT_FILE_NAMES, SAMPLE_BARCODE_FILES)

    conn = db.connect()
    try:
        cursor = conn.cursor()
        if cleaning:
            print(f"Removed {clean(cursor)} seeded part(s)")
        else:
            seed(cursor)
        conn.commit()
        cursor.close()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == '__main__':
    main()
