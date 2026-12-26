"""Help and contact pages for the EOL Tester shell.

Both are built the way the other consoles are - handed a window or a panel
to fill - so the main console can open them in its page area like any
other page.
"""

import tkinter as tk

import config
import db
import data_files
import ui

# Used when the machine has no SUPPORT_COMPANY of its own in .config.
DEFAULT_COMPANY = 'Nice Computers & Industrial Solutions'

# A contact nobody has filled in yet. Better to say so than to print an
# address or a number that goes nowhere.
NOT_SET = 'Not set yet - add it to the .config file'


class Page:
    """A title bar and footer around a scrolling body, shared by the two pages below.

    The body scrolls because these pages are read on whatever screen the
    line PC happens to have, and text that cannot be reached is no help.
    """

    TITLE = ''
    ICON = None

    def __init__(self, root):
        self.root = root
        ui.apply(root)
        self.root.title("EOL Tester - " + self.TITLE)

        # The pink title bar and footer every console carries; the footer is
        # packed before the scrolling body so it keeps the foot of the window
        ui.page_header(root, self.TITLE)
        ui.footer_bar(root)

        area = ui.scrollable(root)
        area.pack(fill='both', expand=True)
        self.area = area

        self.build(area.body)

        # A little air under the last card.
        tk.Frame(area.body, bg=ui.APP_BG, height=ui.PAD_LARGE).pack(fill='x')

    def build(self, body):
        raise NotImplementedError

    def card(self, body, title, icon=None):
        """A titled rounded card down the page. Returns the frame to fill."""
        card = ui.ctk_card(body)
        card.pack(fill='x', padx=ui.PAD_LARGE, pady=(ui.PAD_LARGE, 0))
        ui.ctk_card_header(card, title, icon=icon)

        inner = tk.Frame(card, bg=ui.SURFACE)
        inner.pack(fill='both', expand=True, padx=ui.PAD_LARGE, pady=ui.PAD_LARGE)
        return inner

    def paragraph(self, parent, text, muted=False):
        label = tk.Label(parent, text=text, bg=ui.SURFACE,
                         fg=ui.TEXT_MUTED if muted else ui.TEXT,
                         font=ui.FONT_BODY, justify='left', anchor='w')
        label.pack(fill='x', pady=(0, ui.PAD))
        self.wrap_to_parent(parent, label)
        return label

    def rows(self, parent, pairs):
        """A term and its description per line, with the terms lined up."""
        table = tk.Frame(parent, bg=ui.SURFACE)
        table.pack(fill='x')
        table.grid_columnconfigure(1, weight=1)

        for row, (term, description) in enumerate(pairs):
            tk.Label(table, text=term, bg=ui.SURFACE, fg=ui.ACCENT,
                     font=ui.FONT_BODY_BOLD, anchor='nw').grid(
                         row=row, column=0, sticky='nw', pady=(0, ui.PAD))

            value = tk.Label(table, text=description, bg=ui.SURFACE,
                             fg=ui.TEXT, font=ui.FONT_BODY,
                             justify='left', anchor='nw')
            value.grid(row=row, column=1, sticky='nwe',
                       padx=(ui.PAD_LARGE, 0), pady=(0, ui.PAD))
            self.wrap_to_parent(table, value, reserve=180)
        return table

    def bullets(self, parent, items):
        for item in items:
            self.paragraph(parent, "  -  " + item)

    def wrap_to_parent(self, parent, label, reserve=0):
        """Keep a label's text wrapping to the width it actually has."""
        def resized(event):
            label.config(wraplength=max(event.width - reserve - 2 * ui.PAD, 200))

        parent.bind('<Configure>', resized, add='+')


class HelpConsole(Page):
    """What each console is for, what has to be set before testing, and how to
    teach and read the camera checks."""

    TITLE = 'Help'
    ICON = 'question'

    def __init__(self, root, archive_days=None):
        # Taken from the main console rather than repeated here, so the page
        # cannot quietly drift away from what the application actually does.
        self.archive_days = archive_days
        super().__init__(root)

    # Each tab's title, and the method that fills it when first opened
    TABS = (
        ("Getting started", 'build_getting_started'),
        ("Testing", 'build_starting'),
        ("PLC", 'build_plc'),
        ("Cameras", 'build_vision'),
        ("Teaching", 'build_teaching'),
        ("Labels", 'build_labels'),
        ("Problems", 'build_problems'),
    )

    def build(self, body):
        # Above the scrolling area, so the tabs stay in reach further down
        wrap = tk.Frame(self.root, bg=ui.APP_BG)
        wrap.pack(fill='x', padx=ui.PAD_LARGE, pady=(ui.PAD, 0), before=self.area)
        bar = tk.Frame(wrap, bg=ui.APP_BG)
        bar.pack(fill='x')
        tk.Frame(wrap, bg=ui.BORDER, height=1).pack(fill='x')

        self.tabs, self.tab_pages, self.shown_tab = {}, {}, None
        for title, _ in self.TABS:
            self.add_tab(bar, title)
        self.show_tab(self.TABS[0][0])

    def add_tab(self, bar, title):
        """A tab as on the Vision page: the open one is underlined."""
        tab = tk.Frame(bar, bg=ui.APP_BG, cursor='hand2')
        tab.pack(side='left')
        mark = tk.Frame(tab, bg=ui.APP_BG, height=4)
        mark.pack(side='bottom', fill='x')
        name = tk.Label(tab, text=title, bg=ui.APP_BG, fg=ui.TEXT_MUTED,
                        font=(ui.FONT_FAMILY, 13, 'bold'), padx=18, pady=8)
        name.pack()
        self.tabs[title] = (tab, name, mark)
        for part in (tab, name):
            part.bind('<Button-1>', lambda event: self.show_tab(title))
            part.bind('<Enter>', lambda event: self.paint_tab(title, hover=True))
            part.bind('<Leave>', lambda event: self.paint_tab(title))

    def paint_tab(self, title, hover=False):
        tab, name, mark = self.tabs[title]
        is_open = title == self.shown_tab
        fill = ui.ACCENT_SOFT if hover and not is_open else ui.APP_BG
        tab.config(bg=fill)
        name.config(bg=fill, fg=ui.ACCENT if is_open else ui.TEXT_MUTED)
        mark.config(bg=ui.ACCENT_FILL if is_open else fill)

    def show_tab(self, title):
        """Show one tab's cards from the top, building them the first time."""
        if self.shown_tab:
            self.tab_pages[self.shown_tab].pack_forget()
        self.shown_tab = title
        if title not in self.tab_pages:
            page = self.tab_pages[title] = tk.Frame(self.area.body, bg=ui.APP_BG)
            getattr(self, dict(self.TABS)[title])(page)
        # Above the strip of air at the foot, once that is there
        foot = [w for w in self.area.body.pack_slaves() if w not in self.tab_pages.values()]
        self.tab_pages[title].pack(fill='x', **({'before': foot[0]} if foot else {}))
        self.area.canvas.yview_moveto(0)
        for each in self.tabs:
            self.paint_tab(each)

    def build_getting_started(self, body):
        """What has to be set first, the consoles, signing in and opening."""
        setup = self.card(body, "Before testing can start", icon='box')
        self.paragraph(setup,
                       "A machine has to be identified and given somewhere to "
                       "archive to before it can be tested on. Until both are "
                       "set, COM Ports, Settings, Vision, Test and Work Data stay "
                       "greyed out in the navigation.")
        self.rows(setup, (
            ("Machine ID", "Identifies this machine on the test records."),
            ("Archive folders", "Two of them. Archived results are written to "
                                "both, so one unreachable folder does not lose "
                                "the only copy."),
        ))
        self.paragraph(setup,
                       "All three are set in the Admin console, which is why "
                       "Admin stays available when the others do not.",
                       muted=True)

        consoles = self.card(body, "The consoles", icon='list')
        self.rows(consoles, (
            ("COM Ports", "Serial ports for the PLC, load cells, LVDT and "
                          "scanners. The cameras are set up in Vision."),
            ("Settings", "The models each part number is tested against. "
                         "Asks for a login."),
            ("Vision", "Both cameras, each with a stripe check, an object "
                       "check and an optical measurement, on tabs such as "
                       "CAM1 - STRIPES, CAM1 - OBJ and CAM1 - OPTICAL. Teach "
                       "and test the parts each one checks. A camera fails a "
                       "part if any check taught for it there fails. Asks "
                       "for a login."),
            ("Test", "Runs a part through its test cycle. This is the console "
                     "the application opens into."),
            ("Work Data", "Search past results by part number, date and "
                          "result, and export them to CSV. Select a test to "
                          "see the cameras' pictures of it; click one to "
                          "enlarge it."),
            ("Admin", "Machine ID, archive folders and employee accounts. "
                      "Asks for a login."),
        ))

        login = self.card(body, "Signing in", icon='shield')
        self.paragraph(login,
                       "Settings, Vision and Admin ask for an employee number and "
                       "password. The other consoles open without one.")
        self.paragraph(login,
                       "Employee accounts are added and deactivated in the "
                       "Admin console. A deactivated account is refused at "
                       "the login.")

        startup = self.card(body, "When the application opens", icon='play')
        self.bullets(startup, (
            "The system date is checked against the last recorded test. If "
            "the clock is behind it, the application will not open, because "
            "everything saved next would be misdated.",
            self.archive_message(),
            "The Test console then opens by itself. Closing a page leaves you "
            "on the navigation, which stays on the left the whole time.",
        ))

    def build_starting(self, body):
        """The two ways to start a test."""
        start = self.card(body, "Starting a test", icon='play')
        self.rows(start, (
            ("START on screen", "Both cameras take their pictures once the "
                                "cable lies still, and only then does the "
                                "machine start. The pictures are judged while "
                                "it runs. Use this one for parts with a camera "
                                "check: the pull cannot spoil the pictures."),
            ("Push button", "The button on the machine starts it straight "
                            "away. The cameras take their pictures at the "
                            "same moment and check them while it runs. The "
                            "application reads the button at the address in "
                            "PushButtonPLCAddress.txt, in its folder; without "
                            "it the pictures are taken after the test, so "
                            "leave the cable in place until the camera "
                            "results show."),
        ))
        self.paragraph(start,
                       "The cable is saved once the machine and the cameras "
                       "are both done. Wait for that before starting the next "
                       "one: until then START and Next Model are refused, but "
                       "the push button may still start the machine.")
    def build_plc(self, body):
        self.build_process_status(body)
        self.build_vision_signals(body)

    # What each address in ProcessStatus.txt is, in the file's order (as
    # PROCESS_COIL_NAMES in test_console.py), and what it means
    PROCESS_STATUS = (
        ("AUTO", "The PLC is in automatic mode. It has to be on to test."),
        ("HOME", "The machine is at its home position."),
        ("PULL1 OK", "The 1st pull, the load test, passed."),
        ("PULL1 NG", "The 1st pull failed."),
        ("PULL2 OK", "The 2nd pull, the length test, passed."),
        ("PULL2 NG", "The 2nd pull failed."),
        ("RESULT OK", "The PLC's test is over and the cable passed."),
        ("RESULT NG", "The PLC's test is over and the cable failed."),
        ("CAM1 OK", "Vision PASS: M0088, which the application sends "
                    "after its own camera check."),
        ("CAM1 NG", "Vision NG or ERROR: M0089, sent the same way."),
        ("CAM1 ON", "The PLC has camera 1 switched on. Only shown in the "
                    "terminal."),
    )

    @staticmethod
    def process_addresses():
        """The addresses in this machine's ProcessStatus.txt; none if it is
        missing or empty."""
        try:
            with open(data_files.path(data_files.PROCESS_STATUS)) as f:
                content = f.read().strip()
        except (OSError, UnicodeDecodeError):
            return []
        return [address.strip() for address in content.split(',')] if content else []

    def build_process_status(self, body):
        """The PLC coils that show how far a test is, with this machine's
        own addresses."""
        card = self.card(body, "Process status from the PLC", icon='list')
        self.paragraph(card,
                       "The PLC shows how far a test is on these addresses. "
                       "The lamps AUTO, HOME, 1st PULL, 2nd PULL and TEST "
                       "RESULT on the Test console follow them: green for on "
                       "or OK, red for NG, blue while waiting.")
        addresses = self.process_addresses()
        rows = []
        for i, (name, meaning) in enumerate(self.PROCESS_STATUS):
            address = addresses[i] if i < len(addresses) and addresses[i] else "not set"
            rows.append((name, f"{address}  -  {meaning}"))
        self.rows(card, rows)

        names = {}
        for (name, _), address in zip(self.PROCESS_STATUS, addresses):
            if address:
                names.setdefault(address, []).append(name)
        for address, shared in names.items():
            if len(shared) > 1:
                self.paragraph(card,
                               f"Check this: {address} is set for {' and '.join(shared)}. "
                               f"They always come on together, so one of them is "
                               f"wrong. Ask the PLC programmer for the right "
                               f"address.")
        if not addresses:
            self.paragraph(card,
                           "ProcessStatus.txt is missing from the application's "
                           "folder, or empty, so results from the PLC may not be "
                           "seen.")
        self.paragraph(card,
                       "They come from ProcessStatus.txt in the application's "
                       "folder: one line, separated by commas, in the order "
                       "above. Open the application again after changing it.")
        self.paragraph(card,
                       "RESULT OK or RESULT NG ends the test. The cable is then "
                       "judged by the measured values against their limits and "
                       "by the cameras; RESULT NG alone does not make it NG.")

    def build_vision_signals(self, body):
        """The cameras' verdict as the PLC gets it."""
        signals = self.card(body, "What the PLC is told", icon='list')
        self.rows(signals, (
            ("M0088 on", "Vision PASS: every camera check taught for the part "
                         "passed."),
            ("M0089 on", "Vision NG or ERROR, also when there is no cable or "
                         "no picture."),
            ("Both off", "No camera check is taught for the part, the cameras "
                         "are switched off, or the check is not done yet."),
        ))
        self.paragraph(signals,
                       "The signal comes on as soon as the camera check is "
                       "done, and goes off about a second after the cable is "
                       "saved. The PLC has to wait for it before it gives its "
                       "result, or it comes too late to count there. "
                       "After vision NG or ERROR the application saves the "
                       "cable as NG either way.")
        self.paragraph(signals,
                       "To check it, look in the terminal for WRITE VISION "
                       "PASS or WRITE VISION NG, followed by accepted. If the "
                       "PLC does not react to an accepted signal, its program "
                       "has to be checked.")

    def build_vision(self, body):
        """The camera checks: what they look at, and their results."""
        checks = self.card(body, "The camera checks", icon='camera')
        self.paragraph(checks,
                       "Both cameras check the cable in every test. Only "
                       "checks taught for the part are run, and a camera "
                       "that is switched off checks nothing.")
        self.rows(checks, (
            ("Stripes", "The number, colour and spacing of the stripes, and "
                        "the cable's colour."),
            ("Object", "That the taught object is there, by its picture."),
            ("Optical", "A, from the cap's tip to where the foam starts, and "
                        "B, the foam's length, against their limits in mm. "
                        "Also that the cap has the colour it was taught "
                        "with."),
        ))

        results = self.card(body, "What the camera results mean", icon='list')
        self.rows(results, (
            ("PASS", "Every check taught for the part passed."),
            ("NG", "The part is wrong. Stripes: the count, a stripe's colour, "
                   "the spacing or the cable's colour. Optical: A or B is "
                   "outside its limits."),
            ("ERROR", "The cap is another colour than taught, for example "
                      "OPTICAL ERROR GREEN CAP; or the part could not be "
                      "judged: the cap or foam was not found, or the picture "
                      "is blurred, too dark or too bright."),
            ("No cable", "The stripe check found no cable. Nothing is saved "
                         "when the pictures were taken before the machine "
                         "started: wait for it to finish, place the cable and "
                         "start again. When they were taken after the test, "
                         "it is saved as NG."),
        ))
        self.paragraph(results,
                       "NG and ERROR both save the cable as NG, whatever the "
                       "PLC test says, and it gets no label. If the "
                       "pictures come first and a camera gives none, the PLC "
                       "test does not start.")

    def build_teaching(self, body):
        """Teaching parts to the cameras, and when to teach them again."""
        teaching = self.card(body, "Teaching the stripes and the optical "
                                   "measurement", icon='box')
        self.rows(teaching, (
            ("Stripes", "Press Teach New Part on the camera's STRIPES tab and "
                        "capture a good part. Draw the cable ROI and the "
                        "stripes ROI, then choose the colours and the count. "
                        "Choose the real colour of the stripes: if the "
                        "picture shows another one, correct the exposure "
                        "first."),
            ("Optical", "Press Calibrate on the camera's OPTICAL tab once, "
                        "with two points whose distance apart you know. Then "
                        "press Teach New Part, draw the inspection area, the "
                        "cap and the foam, and type the limits from the "
                        "part's drawing."),
            ("Afterwards", "Press Run Test with a good part, and then with a "
                           "bad one."),
        ))
        self.paragraph(teaching, "Teach a part again when:")
        self.bullets(teaching, (
            "The camera was moved, refocused or set to another size. For the "
            "optical measurement, calibrate again first.",
            "The exposure or the lamp was changed and a good part no longer "
            "passes.",
            "The part's cap, stripes or foam changed.",
            "The cap now lies elsewhere in the fixture. It is looked for only "
            "where it was taught and a little round it.",
        ))

    # As print_barcode_label_async() in test_console.py fills them in
    LABEL_PLACEHOLDERS = (
        ("@traceabilityCode@", "The cable's traceability code, which the scan "
                               "looks for."),
        ("@lotNo@", "The cable's lot number, 7 digits, such as 0000062."),
        ("@partNumber@", "Part number."),
        ("@modelName@", "Model name."),
        ("@alcCode@", "ALC code the part was loaded with."),
        ("@vendorCode@", "Vendor code, from Settings."),
        ("@eoNumber@", "EO number, from Settings."),
        ("@specialData@", "Special data, from Settings."),
        ("@initialID@", "Initial ID, from Settings."),
        ("@supplierSection@", "Supplier section, from Settings."),
        ("@L1MaxValue@", "Highest L1 of the test, such as 5.0. The same for "
                         "@L2MaxValue@, @L3MaxValue@ and @L4MaxValue@."),
        ("@P01Value@", "P1 with its sign, such as +2.00. The same for "
                       "@P02Value@, @P03Value@ and @P04Value@."),
        ("@ddMMyy@", "Date of printing: day, month, year, such as 261226."),
        ("@HH:mm:ss@", "Time of printing, such as 12:00:10."),
        ("@machineID@", "This machine's ID."),
        ("@machineID_NoAlphabet@", "The machine ID without its first two "
                                   "characters."),
    )

    def build_labels(self, body):
        """The printed label, its scan, and the labels on the part's image."""
        printed = self.card(body, "The printed label", icon='clipboard')
        self.paragraph(printed,
                       "A label is printed only for a cable saved as OK: every "
                       "measured value within its limits, every camera check "
                       "passed, and the test stored in the database. An NG "
                       "cable gets no label and no lot number.")
        self.rows(printed, (
            ("Barcode Type", "Chosen for each part in Settings, from the names "
                             "in BarcodePrintFileNames.txt."),
            ("Label file", "The design, in a .prn file of the same name in the "
                           "application's folder: LABEL-A needs LABEL-A.prn. "
                           "Load the part again after changing it."),
            ("Printer", "The Windows printer named by LABEL_PRINTER_NAME in "
                        "the .config file. Here: "
                        + str(config.get('LABEL_PRINTER_NAME', 'EOL_LABEL_PRNTR')) + "."),
        ))

        fields = self.card(body, "Placeholders in the label file", icon='list')
        self.paragraph(fields,
                       "Write these in the .prn file where the value belongs. "
                       "Each is replaced as the label is printed. Capital and "
                       "small letters have to match, with an @ at both ends; "
                       "anything else is printed as it stands.")
        self.rows(fields, self.LABEL_PLACEHOLDERS)
        self.paragraph(fields,
                       "The label's barcode has to contain @traceabilityCode@, "
                       "or its scan is always NG.")

        scan = self.card(body, "Scanning the printed label", icon='list')
        self.paragraph(scan,
                       "After printing, scan the label in the box that opens "
                       "on the Test console.")
        self.rows(scan, (
            ("OK", "The label carries this cable's traceability code."),
            ("NG", "It carries another code. Do not fix it to the part: paste "
                   "it in the production log book as NG."),
            ("***", "The label was not scanned in time, or could not be read."),
        ))

        image = self.card(body, "The labels on the part's image", icon='box')
        self.paragraph(image,
                       "They show the part-presence sensors: steady green when "
                       "the sensor is on, blinking when it is off.")
        self.rows(image, (
            ("Placing them", "In Settings, load the part's image and drag the "
                             "labels onto it. Double-click the ON or OFF text "
                             "under Label Details to change it."),
            ("Names", "partlabels.txt holds the 16 names, separated by commas: "
                      "three characters each, all different."),
            ("Sensors", "InputSensors.txt holds the sensors' addresses, "
                        "separated by commas. The first belongs to the first "
                        "label, and so on."),
        ))

    def build_problems(self, body):
        """What to do when a test does not start or a good part fails."""
        stopped = self.card(body, "When a test does not start", icon='question')
        self.rows(stopped, (
            ("(not set)", "\"Machine On (not set)\" means that "
                          "MachineOnPLCCoilAddress.txt is missing from the "
                          "application's folder, or empty. It holds one "
                          "address, such as M1000; ask the PLC programmer "
                          "for this machine's. Open the application again "
                          "after changing it."),
            ("Not configured", "A camera is switched on but has no device. "
                               "Choose it in Vision, or switch the camera "
                               "off there."),
            ("Wait", "The last cable is still being checked or saved."),
        ))

        self.paragraph(stopped,
                       "Each step of a test is printed in the terminal. The "
                       "installed program has none: its lines are in "
                       "terminal.log, in the logs folder beside it.")

        label = self.card(body, "When an OK cable gets no label", icon='question')
        self.rows(label, (
            ("Barcode Type", "Check in Settings that the part has one, and not "
                             "NO-LABEL."),
            ("Label file", "\"No barcode template content available\" in the "
                           "terminal means the part's .prn file is missing "
                           "from the application's folder, or empty."),
            ("Printer", "\"Printing failed\" shows why. Check that the printer "
                        "is on and has the name shown under Labels."),
        ))

        trouble = self.card(body, "When a good part fails a camera check",
                            icon='question')
        self.rows(trouble, (
            ("Wrong colour", "Check the lamp. Too bright a picture turns "
                             "orange stripes nearly yellow, and changes the "
                             "cap's colour: lower the exposure in the "
                             "camera's Configure window, then teach the "
                             "affected parts again."),
            ("Extra stripe", "Clear away anything coloured beside the cable, "
                             "and draw the cable ROI as narrow as the cable's "
                             "movement allows."),
            ("Cap not found", "Check that the cable has its cap and that it "
                              "lies where it was taught."),
            ("Foam not found", "Check that the foam is inside the inspection "
                               "area and that nothing covers it."),
        ))
        self.paragraph(trouble,
                       "Pictures of the tests are kept in the vision_captures "
                       "folder for 30 days, and a smaller copy stays in the "
                       "database. When the stripe check or the optical "
                       "measurement gives ERROR, the camera's own picture is "
                       "kept in that folder too, with raw in its name: send "
                       "that one when reporting a problem.",
                       muted=True)

    def archive_message(self):
        if self.archive_days is None:
            return ("Results past the retention window are written out to "
                    "both archive folders as a CSV.")
        return ("Results older than {} days are written out to both archive "
                "folders as a CSV.".format(self.archive_days))


class ContactConsole(Page):
    """Who to call, and the details worth having ready before calling."""

    TITLE = 'Contact'
    ICON = 'mail'

    def build(self, body):
        support = self.card(body, "Support", icon='mail')
        self.rows(support, (
            ("Company", config.get('SUPPORT_COMPANY', DEFAULT_COMPANY)),
            ("Email", config.get('SUPPORT_EMAIL', NOT_SET)),
            ("Phone", config.get('SUPPORT_PHONE', NOT_SET)),
        ))

        machine = self.card(body, "This machine", icon='gear')
        self.paragraph(machine, "Quote these when reporting a problem.")
        self.rows(machine, self.machine_details())

        ready = self.card(body, "Worth having ready", icon='clipboard')
        self.bullets(ready, (
            "The part number and lot number being tested.",
            "What the last step on screen was, and what the PLC was doing.",
            "Anything printed in the console window behind the application.",
        ))

    def machine_details(self):
        """Facts about this machine, with nothing secret among them."""
        details = [
            ("Machine ID", config.get('MACHINE_ID', 'Not set')),
            ("PLC port", config.get('PLC_COM_PORT', 'Not set')),
        ]

        # Host and database name only: the credentials stay out of a page
        # that anyone walking past the machine can read.
        try:
            database = db.get_config()
            details.append(("Database",
                            "{} on {}".format(database.get('database', '?'),
                                              database.get('host', '?'))))
        except Exception as e:
            details.append(("Database", "Could not be read: {}".format(e)))

        details.append(("Settings file", config.CONFIG_FILE))
        return details
