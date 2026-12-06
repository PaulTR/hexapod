/* ==========================================================================
   STS3215 18-DOF Hexapod — Interactive 3D Step-by-Step Assembly Guide
   Loads real generated binary STLs + hardware meshes via Three.js STLLoader
   using inline bundle_data.js (works 100% natively on file://) or
   ../dist/parts_manifest.json when served over HTTP.
   ========================================================================== */

const MANIFEST_URL = "../dist/parts_manifest.json";
const CAD_SCALE = 0.01; // 100 mm = 1.0 Three.js world unit

// Detailed engineering guidance for all 12 real-world assembly steps
const STEP_DETAILS = {
  1: {
    time: "~20 min",
    tools: ["Waveshare Bus Servo Adapter (Jumper B)", "USB-A to USB-C cable", "12V power supply / KBT pack", "Permanent marker / ID labels"],
    callout: {
      level: "danger",
      title: "MANDATORY BEFORE ATTACHING ANY HORNS",
      text: "Verify the Waveshare adapter jumper is set to Position B (USB-to-Serial), flash STS3215 IDs 1–18 one servo at a time, command every servo to exact center 2048 (0 deg), and set the EEPROM/RAM torque limit cap to 60% (1.76 N*m) BEFORE bolting any aluminum horn. Misindexed splines will bind joints on power-up."
    },
    actions: [
      "Confirm the Waveshare Bus Servo Adapter (A) mode jumper is on Position B (USB-to-Serial), then connect ONE Feetech STS3215 (1:345) servo at a time (12V supplied, USB connected to PC or Raspberry Pi 5).",
      "Assign unique IDs 1–18 and stick a small numbered label on each servo housing: Left legs Port 1 = FL (1–3), ML (4–6), RL (7–9); Right legs Port 2 = FR (10–12), MR (13–15), RR (16–18).",
      "Command each servo to neutral position 2048 (0 deg) and verify smooth motion without grinding.",
      "Program the 60% torque cap (max torque register = 600 / 1000 = 1.76 N*m) and moderate acceleration profile to stay safely inside the KBT 12V 5200mAh 5A continuous / 10A peak BMS limit.",
      "Keep all 18 aluminum 25T Ø20 mm disc horns and rear idlers unmounted until Steps 8–10."
    ],
    commandsHeading: "Motor ID & Zeroing Script (No LeRobot Required)",
    showMotorIdPicker: true,
    commands: [
      {
        title: "1) Find Your USB Serial Port (macOS, Linux / Pi 5, Windows)",
        code: `# Lists connected USB serial ports (e.g. /dev/ttyACM0 or /dev/cu.usbmodemXXXX):\nuv run hexapod-setup-servos --find-port`,
        note: "Copy the Waveshare port printed by this command and paste it into the USB Serial Port box above — every command below updates automatically."
      },
      {
        title: "2) Set One Motor's ID & Zero Position (Plug In ONLY ONE Servo)",
        code: `# Assigns ID {{ID}} ({{MOTOR_LABEL}}), locks 60% BMS torque cap (600/1000),\n# and moves the shaft to zero angle 0 deg (2048 ticks, midpoint of 0..4095):\nuv run hexapod-setup-servos --port {{PORT}} --id {{ID}}\n\n# Need literal raw encoder tick 0 instead of 0 deg center (2048)? Add --zero:\nuv run hexapod-setup-servos --port {{PORT}} --id {{ID}} --zero`,
        note: "Refuses to flash if >1 servo is detected on the bus, so you can never overwrite a daisy chain. Use the default 0 deg center (2048 ticks) for hexapod assembly so joints stay centered in their 0..4095 range."
      },
      {
        title: "3) Guided All-18 Wizard (Flashes & Zeroes IDs 1–18 in Order)",
        code: `# Steps interactively through IDs 1..18 (plug ONE servo in at a time):\nuv run hexapod-setup-servos --port {{PORT}}`,
        note: "Press Enter after plugging in each servo and stick a numbered tape label (1–18) on its body immediately."
      },
      {
        title: "4) All 18 Single-Motor Commands (Ready to Copy-Paste)",
        code: `{{ALL_18_COMMANDS}}`,
        note: "Every line uses the USB Serial Port you pasted above. Connect ONLY ONE servo at a time before running each line."
      }
    ],
    visualNote: "3D Preview: All 18 STS3215 servos (IDs 1–18) and the Waveshare Bus Servo Adapter are highlighted across the ghosted frame."
  },
  2: {
    time: "~10 min",
    tools: ["2.5 mm hex driver", "10x M3 hex nuts", "4x M3x12 screws", "Velcro battery strap"],
    callout: {
      level: "warning",
      title: "KBT 12V 5200mAh Battery Orientation & BMS Care",
      text: "Keep the bare red (+12V) and black (GND) leads insulated with electrical tape or open WAGO ports until Step 5. Never short the bare leads — the KBT pack BMS trips at ~10A peak."
    },
    actions: [
      "Press all 10x M3 captive hex nuts firmly into the hexagonal nut pockets on chassis_bottom_deck_x1.stl (6x standoff locations + 4x battery bay corners).",
      "Thread a 20 mm Velcro strap through the retention slots in battery_cradle_hatch_x1.stl.",
      "Place the KBT 12V 5200mAh Li-ion pack (70 x 55 x 38 mm, 295 g) flat on the floor of battery_cradle_hatch_x1.stl so its corner wire bundle (red/black bare leads + charging barrel) sits inside either open rear corner cutout (-X/+Y label-up or -X/-Y label-down) with zero pinching.",
      "Bolt battery_cradle_hatch_x1.stl flush underneath chassis_bottom_deck_x1.stl using 4x M3x12 screws at the inboard (±40.5, ±12.0) ears and cinch the Velcro strap snugly.",
      "Feed the insulated bare red/black leads (and tuck the charging barrel plug) cleanly up through the matching rear-corner relief cutout in chassis_bottom_deck_x1.stl toward the upper deck WAGO bay."
    ]
  },
  3: {
    time: "~15 min",
    tools: ["1.5 mm hex / PH1 driver", "24x M2x6/8 (PA2.0) factory body screws (4 per coxa servo)"],
    callout: {
      level: "info",
      title: "Asymmetric ST3215.dxf Wire-Side (-Z) Seat & 8 × M2 Coxa Mount",
      text: "The +45°/+90°/+135° (left) and -45°/-90°/-135° (right) leg angles are fixed by exact asymmetric ST3215.dxf seats in chassis_bottom_deck_x1.stl (19.3 mm rear-block pocket + 20.4 mm twin 3-pin plug window). Orient each coxa servo wire-side (-Z) DOWN and sticker-side (+Z) UP — every coxa servo bolts positively with 8 × M2 (PA2.0) screws (4 underneath here + 4 from above in Step 4 = 48× coxa M2; 120× M2 total across the robot)!"
    },
    actions: [
      "Verify servo IDs before mounting onto the exact ST3215.dxf deck seats: Left side FL (+45°) = ID 1, ML (+90°) = ID 4, RL (+135°) = ID 7.",
      "Verify Right side: FR (-45°) = ID 10, MR (-90°) = ID 13, RR (-135°) = ID 16.",
      "Drop each coxa STS3215 (centered at 2048) straight down onto its bottom seat (Z = -15.60 mm) in chassis_bottom_deck_x1.stl with the wire side (-Z) facing DOWN (raised 18.48 mm rear block seated inside the 19.3 mm pocket, recessed twin 3-pin TTL sockets centered over the 20.4 mm through-deck plug window) and the 25T spline + sticker side (+Z) facing UP at the outer hip cutout.",
      "Screw all 6 coxa servos into chassis_bottom_deck_x1.stl from underneath using 4 × M2×6/8 (PA2.0) factory body screws per servo (24 total) into the exact bottom factory holes (24.45 × 20.50 mm pitch: x = -8.30, -32.75 mm; y = ±10.25 mm) — snug firmly without stripping the plastic case bosses."
    ]
  },
  4: {
    time: "~15 min",
    tools: ["2.5 mm & 1.5 mm hex / PH1 drivers", "6x M3x50 through-bolts + 6x M3 flat washers (1 mm)", "24x M2x6/8 (PA2.0) factory body screws", "2x M3 hex nuts (front camera nose ONLY)"],
    callout: {
      level: "warning",
      title: "BOLT BARE TOP DECK + ALL 24 TOP COXA M2 SCREWS FIRST — BEFORE STEP 5 ELECTRONICS!",
      text: "Only 2x M3 captive nose nuts need pre-seating on the bare top deck (zero underside M2.5 nuts!). Lower chassis_top_deck_x1.stl straight down onto the 6 standoffs and +Z sticker bosses (15.0 mm full-length sticker pockets), bolt straight through with 6x M3x50 + 1 mm M3 flat washers into the bottom captive M3 nuts, then drive all 24 × M2×6/8 top coxa screws straight down through 24/24 unobstructed vertical bores (completing 8 × M2 per coxa servo = 48× coxa M2) BEFORE Step 5 electronics!"
    },
    actions: [
      "Pre-seat ONLY 2x M3 captive hex nuts into the underside front nose traps at (80, ±14) on chassis_top_deck_x1.stl (zero underside M2.5 nuts — all top-deck electronics mount strictly top-down in Step 5!).",
      "Stand all 6x chassis_standoff_column_x6.stl (40 mm octagonal pillars) over the 6 perimeter standoff bosses on chassis_bottom_deck_x1.stl.",
      "Feed the KBT battery bare leads cleanly up through the rear battery 12V bay directly between both WAGO 221-413 snap-in cradles ((-64.0, 0.0)) as you lower chassis_top_deck_x1.stl straight down onto the 6 columns and the Z = +16.40 mm coxa servo top seats, letting each +Z raised sticker boss seat cleanly inside its 15.0 mm full-length sticker pocket.",
      "Drop 6x M3x50 through-bolts WITH 1 mm M3 flat washers into the top deck pockets (each Ø5.5 mm socket head nests flush inside the top hex counterbore), pass all the way through the 40 mm standoffs into the bottom captive M3 hex nuts, and tighten evenly in a star pattern.",
      "Fasten all 6 coxa servos from above using 4 × M2×6/8 (PA2.0) factory body screws per servo (24 total through 24/24 unobstructed vertical bores, recessed flush below Z = +26 mm; 48× M2 across Steps 3 & 4) into the exact top factory holes (20.70 × 20.50 mm pitch: x = -8.30, -29.00 mm; y = ±10.25 mm) — BEFORE pressing inserts or bolting electronics in Step 5! The front pair (x = -8.30 mm) installs cleanly through the open hip cutout before Step 8 mounts the coxa clevis."
    ]
  },
  5: {
    time: "~20 min",
    tools: ["Soldering iron (~230-250 C PETG)", "4x M2.5 + 2x M3 blind heat-set brass inserts", "4x Waveshare included M2.5 brass hex standoffs", "4x M2.5x6/8 + 2x M3x8 screws + 4x Waveshare M2.5 screws", "Raspberry Pi 5", "KLUNOXJ 12V->5V 5A straight USB-C buck converter", "2x WAGO 221-413 (snap-in, zero zip ties!)"],
    callout: {
      level: "danger",
      title: "100% TOP-DOWN SERVICEABLE MOUNT — KEEP PI 5 USB-C UNPLUGGED UNTIL STEP 12!",
      text: "Press all 6 blind heat-set inserts (4x M2.5 Pi + 2x M3 Buck) and 4x Waveshare brass standoffs straight down from above — zero underside nuts and zero zip ties on electronics! Route the KLUNOXJ buck's straight USB-C cable across the short ~39 mm central corridor to the front-center Pi 5 USB-C port (+13.0, +21.3 mm), but leave it UNPLUGGED and keep both open-top WAGO levers OPEN until Step 12!"
    },
    actions: [
      "Press 4x M2.5 blind heat-set brass inserts straight down into the 4 symmetric front-center Pi 5 bosses ((+16.5/+65.5, ±29.0), Ø3.60 x 5.5 mm blind pockets with 7.5 mm solid floor) and 2x M3 blind heat-set brass inserts into the rear-mid KLUNOXJ Buck bosses ((-52.0, -15.0) & (+4.0, -15.0), 56.0 mm pitch, Ø4.20 x 5.8 mm blind pockets with 2.2 mm solid floor).",
      "Press Waveshare's 4x included M2.5 brass hex standoffs straight down into the 4 rear-left SO-ARM101 Ø5.00 mm blind teardrop sockets ((-44.0/-16.0, +12.5/+49.5), 4.5 mm deep, 6.5 mm solid floor — firm press-fit, no soldering iron needed).",
      "Snap both WAGO 221-413 lever-nut blocks straight down into the rear symmetric side-retention cradles at (-70.0, +21.0) (+12V Red, left) and (-70.0, -21.0) (GND Black, right) with wires entering the wide-open 14.65 mm +X side — twin beveled side-clips retain each block with zero zip ties while keeping all top orange levers 100% unobstructed!",
      "Seat the KLUNOXJ 12V->5V 5A potted buck converter (46 x 32 x 18 mm body) onto the rear-mid coplanar +2.0 mm raised bed at (-24.0, -15.0) (yaw = 0°, 4 low corner alignment L-bumpers with 22 mm wide-open ±X ear/wire ends) and bolt strictly from above using 2x M3x8 screws into the 2x M3 blind heat-set inserts.",
      "Bolt Waveshare Bus Servo Adapter (A) onto the 4 pressed brass standoffs at rear-left (-30.0, +31.0) (yaw = +90°: USB-C faces +Y open air, 12V screw terminal faces -Y toward WAGO/Buck, Port 1 & 2 headers sit directly over the (-28.0, +27.0) under-board bus bay) using its 4x included M2.5 screws; verify mode jumper is on Position B (USB-to-Serial) and optionally wire a 2200 uF 16V low-ESR capacitor across the 12V terminals.",
      "Bolt Raspberry Pi 5 onto the 4x 7.0 mm front-center bosses at (+41.0, -10.0) (yaw = -90°: 40-pin GPIO faces +X front, 4x USB-A & Ethernet face -Y right open air, microSD & power button face +Y left open air, and USB-C power sits at (+13.0, +21.3 mm) facing -X into a 26.5 mm open corridor) using 4x M2.5x6/8 screws strictly from above.",
      "Land KBT battery leads (up from (-64, 0) bay), Waveshare 12V leads (via (-30, 5.5) trough), and KLUNOXJ buck 12V leads into the +12V and GND WAGO 221-413 lever ports — leave the KBT +12V lever OPEN until Step 12. Route the buck's straight USB-C cable across the short ~39 mm central corridor to Pi 5 (+13.0, +21.3 mm) (leave unplugged until Step 12) and connect the 15 cm USB-A to USB-C data cable from a Pi 5 USB-A port to the Waveshare adapter."
    ]
  },
  6: {
    time: "~10 min",
    tools: ["1.5 mm / PH1 & 2.5 mm hex drivers", "4x M2 (PA2.0) motor screws (self-tapping, zero M2 nuts)", "2x M3x10 screws + 2x M3 hex nuts"],
    callout: {
      level: "info",
      title: "SO-ARM101 Faceplate Top-Mounted -10 deg Nose Bracket (Zero M2 Nuts!)",
      text: "camera_mount_32x32_x1.stl replicates the exact SO-ARM101 wrist-camera faceplate (16×16 mm lens turret + 27×6.5 mm horizontal ear cutout and 4× Ø1.95 mm self-tapping PA2.0/M2 pilot holes at 27×27 mm pitch — using the exact same small screws as the STS3215 motors, no M2 nuts!). Bolts on TOP of chassis_top_deck_x1.stl at (80, ±14) so the rear USB cord clears the front standoff by 24 mm."
    },
    actions: [
      "Place the 32x32 mm USB UVC camera PCB flat against the rear face of camera_mount_32x32_x1.stl so its square lens turret and horizontal side mounting ears pass cleanly through the central SO-ARM101 '+' cutout (16x16 mm + 27x6.5 mm) with the rear JST/USB connector exiting straight back (-X).",
      "Fasten the camera PCB from behind using 4x small M2 (PA2.0) motor screws directly into the 4x Ø1.95 mm self-tapping pilot holes (27x27 mm pitch, zero M2 hex nuts needed — snug gently without flexing the PCB).",
      "Seat camera_mount_32x32_x1.stl flat on TOP of the front (+X) nose of chassis_top_deck_x1.stl (its rear semicircular notch clears the (73, 0) front standoff bolt) and fasten straight down with 2x M3x10 screws at (80, ±14) using unobstructed vertical 2.5 mm hex-key access.",
      "Route the wide-open rear camera USB cord straight back cleanly above the front standoff column, tuck slack through the front-right camera USB bay ((75.0, -28.0)) using the flush harness zip-tie anchor at (17.0, -53.0), and plug directly into an adjacent Raspberry Pi 5 USB-A port on the front-center Pi's right (-Y) edge."
    ]
  },
  7: {
    time: "~15 min",
    tools: ["1.5 mm hex / PH1 driver", "36x M2x6 (PA2.0) factory body screws (6 per femur servo)"],
    callout: {
      level: "info",
      title: "Open-Top (+Z) Drop-In & Asymmetric 6 × M2 SO-ARM101 Mount",
      text: "Slide each femur servo (FL=ID 2, ML=ID 5, RL=ID 8, FR=ID 11, MR=ID 14, RR=ID 17) straight DOWN from the open +Z top of coxa_clevis_bracket_x6.stl with the sticker side + 25T spline facing +Y_leg (LEFT looking outward) and the wire side facing the open -Y bay. Bolt with 6 × M2×6 (PA2.0) screws per servo (4 on +Y sticker side + 2 lower-front on -Y wire side = 36 total) — zero force and completely unobstructed 3-pin sockets!"
    },
    actions: [
      "Slide each femur STS3215 servo (centered at 2048) straight DOWN from the open +Z top into coxa_clevis_bracket_x6.stl with its sticker side + 25T output spline (at the +46 mm radial pitch axis) facing +Y_leg (LEFT when looking radially outward from the body; RIGHT when facing the leg from outside) so the 14.0 mm raised sticker boss glides cleanly down the 15.0 mm +Y slot.",
      "Confirm the servo's wire side (-Y) faces the open -Y bay so its raised rear block and recessed twin 3-pin TTL bus sockets remain 100% open and unobstructed for Step 11 cabling.",
      "Fasten all 6 femur servos using 6 × M2×6 (PA2.0) factory body screws per servo (36 total — 4 on the +Y sticker side into the 20.70 × 20.50 mm factory holes, plus 2 lower-front screws on the -Y wire side below the 3-pin plug bay).",
      "Verify every femur servo is seated rock-solid with zero play and still centered at 2048."
    ]
  },
  8: {
    time: "~20 min",
    tools: ["2.5 mm hex / PH1 driver", "48x M3x6 horn bolts (8 per leg)", "6x M3x6 center shaft + 6x PA3.0x5 rear idler screws", "6x 25T aluminum horns + 6x rear idler aluminum horns"],
    callout: {
      level: "warning",
      title: "Exact 36.50 mm SO-ARM101 Dual-Shear Span & 4+4 × M3×6 Threaded Aluminum Horns",
      text: "Slip each horn & coxa_clevis_bracket_x6.stl (36.50 mm exact SO-ARM101 flat horn span: +18.95 / -17.55 mm) on at 2048 ticks pointing STRAIGHT RADIALLY OUTWARD (q_coxa = 0°; ±7.2° tooth error is removed in Step 12). Bolt BOTH the front 25T aluminum horn (4 × M3×6) AND the rear idler aluminum horn (4 × M3×6) directly into the aluminum horns' M3 threads — no nuts needed!"
    },
    actions: [
      "Seat one Ø20 mm 25T aluminum disc horn onto the top spline of each of the 6 coxa servos (IDs 1, 4, 7, 10, 13, 16) at the tooth closest to straight radially outward, and secure with its center M3×6 shaft screw.",
      "Mount one coaxial rear idler aluminum horn onto the underside (-Z) idler hub of each coxa servo using its PA3.0×5 rear idler screw (included with STS3215).",
      "Slip each populated coxa_clevis_bracket_x6.stl (36.50 mm exact SO-ARM101 flat horn span) over its coxa servo so the upper arm sits flush on the front 25T aluminum horn (+18.95 mm) and the lower arm sits flush on the rear idler aluminum horn (-17.55 mm).",
      "Bolt coxa_clevis_bracket_x6.stl to BOTH the front 25T aluminum horn (4 × M3×6 directly into the horn's M3 threads — no nuts!) AND the rear idler aluminum horn (4 × M3×6 directly into the idler's M3 threads — no nuts!) on the Ø14.0 mm PCD — 8 × M3×6 per leg (48 total).",
      "Confirm smooth manual alignment across ±45° with zero binding against the chassis deck hip cutouts."
    ]
  },
  9: {
    time: "~20 min",
    tools: ["1.5 mm & 2.5 mm hex / PH1 drivers", "36x M2x6 (PA2.0) factory body screws (6 per tibia servo)", "48x M3x6 horn bolts (8 per leg)", "6x M3x6 center shaft + 6x PA3.0x5 rear idler screws"],
    callout: {
      level: "info",
      title: "Open-Front (+X) SO-ARM101 Slide-In (6 × M2), L_femur = 78 mm & Horizontal Zero",
      text: "Slide each tibia servo (FL=3, ML=6, RL=9, FR=12, MR=15, RR=18) straight IN from the open +X front of femur_link_x6.stl (L_femur = 78 mm, exact SO-ARM101 style) with sticker side + 25T spline facing +Y_leg and wire side facing open -Y. Bolt with 6 × M2×6 per servo (4 on +Y sticker + 2 rear on -Y wire = 36 total; 120× M2 total across the robot), then mount each femur link STRAIGHT HORIZONTAL (0°) at 2048 with 4+4 × M3×6 horn bolts!"
    },
    actions: [
      "Slide all 6 tibia STS3215 servos (IDs 3, 6, 9, 12, 15, 18, centered at 2048) straight IN from the open +X front into femur_link_x6.stl (L_femur = 78 mm, exact SO-ARM101 style) with the sticker side + 25T spline facing +Y_leg (gliding cleanly along the 15.0 mm open-front sticker slot) and the wire side facing the open -Y bay with completely unobstructed twin 3-pin sockets.",
      "Screw all 6 tibia servos into femur_link_x6.stl using 6 × M2×6 (PA2.0) factory body screws per servo (36 total — 4 on the +Y sticker side + 2 rear screws on the closed end of the -Y wire side).",
      "With each femur servo (IDs 2, 5, 8, 11, 14, 17) at 2048 ticks, install the front Ø20 mm 25T aluminum horn (center M3×6 shaft screw) so the femur link sits STRAIGHT HORIZONTAL (0°), and install the coaxial rear idler aluminum horn (PA3.0×5 rear idler screw).",
      "Slide the exact 36.50 mm SO-ARM101 flat open-U double-shear root of each femur_link_x6.stl over its femur servo's front & rear aluminum horns and bolt with 8 × M3×6 per leg (48 total — 4 × M3×6 front horn + 4 × M3×6 rear idler horn, threading directly into the aluminum horns' M3 threads with no nuts!).",
      "Verify the L_femur = 78 mm open-U geometry clears the femur servo tail across the full -65 deg to +75 deg pitch sweep with zero interference."
    ]
  },
  10: {
    time: "~15 min",
    tools: ["2.5 mm hex / PH1 driver", "48x M3x6 horn bolts (8 per leg)", "6x M3x6 center shaft + 6x PA3.0x5 rear idler screws", "Adhesive rubber foot pads (optional)"],
    callout: {
      level: "warning",
      title: "CRITICAL TIBIA INDEXING: Mount at 90° Straight DOWN (q_tibia = -90° at 2048)!",
      text: "Because the tibia's MuJoCo range is [-135°, -25°] (neutral stand -105°), mount each tibia_link_x6.stl (36.50 mm exact SO-ARM101 flat horn span) at a crisp 90° RIGHT ANGLE STRAIGHT DOWN (forming an L-shape with the horizontal femur) while the tibia servo sits at 2048 ticks — bolted with 4+4 × M3×6 directly into BOTH M3-threaded aluminum horns (no nuts!)."
    },
    actions: [
      "With each tibia servo (IDs 3, 6, 9, 12, 15, 18) centered at 2048 ticks, install the front Ø20 mm 25T aluminum horn (center M3×6 shaft screw) so tibia_link_x6.stl hangs STRAIGHT VERTICAL DOWN (90° L-shape relative to the horizontal femur -> q_tibia = -90°), and install the coaxial rear idler aluminum horn (PA3.0×5 rear idler screw).",
      "Couple each tibia_link_x6.stl (36.50 mm flat span) onto its tibia servo's front & rear M3-threaded aluminum horns using 8 × M3×6 per leg (48 total — 4 × M3×6 front horn + 4 × M3×6 rear idler horn, threading directly into the aluminum horns with no nuts!).",
      "Press 6 × M3×5 heat-set brass inserts into the Ø4.20 mm blind axial ankle pockets on tibia_link_x6.stl, slip the 6 × support-free 95A TPU foot boots (foot_boot_tpu_x6.stl) onto each tibia tip, and retain with 1 × M3×10 or M3×12 SHCS per foot (recessed counterbore keeps screw heads well clear of the floor).",
      "Double-check all 18 dual-axis joints across the full -135° to -25° tibia sweep: every joint should feel crisp and play-free with zero cantilever flex."
    ]
  },
  11: {
    time: "~15 min",
    tools: ["18x 3-pin STS3215 TTL bus cables", "2x passive 3-to-1 Molex 5264-3P splitters (NOT JST-SM LED splitters)", "12–18x small zip ties (2.5 × 100 mm)"],
    callout: {
      level: "warning",
      title: "2-Branch Bus via Two Passive 3-to-1 Molex 5264-3P Splitters (Never JST-SM!)",
      text: "Split current evenly across both Waveshare Bus Servo Adapter headers using two passive 3-to-1 Molex 5264-3P splitters (2.54 mm pitch, 1 splitter per Waveshare port): Port 1 (Left) feeds FL (1→2→3), ML (4→5→6), and RL (7→8→9); Port 2 (Right) feeds FR (10→11→12), MR (13→14→15), and RR (16→17→18). Warn: do NOT use JST-SM LED-strip splitters — they are physically incompatible with Feetech 5264-3P servo connectors!"
    },
    actions: [
      "Plug one passive 3-to-1 Molex 5264-3P splitter (2.54 mm pitch) into Waveshare Port 1 (Left) to branch cleanly to all three left legs: FL (1→2→3), ML (4→5→6), and RL (7→8→9). Never substitute incompatible JST-SM LED-strip splitters.",
      "Plug the second passive 3-to-1 Molex 5264-3P splitter into Waveshare Port 2 (Right) to branch cleanly to all three right legs: FR (10→11→12), MR (13→14→15), and RR (16→17→18).",
      "Within each leg, daisy-chain the 3-pin STS3215 TTL bus cables from Coxa → Femur → Tibia via each servo's twin recessed 3-pin 5264 sockets.",
      "Secure cables neatly along the femur and tibia truss slots using small zip ties (trim tails flush), leaving a gentle 15–20 mm service loop across every coxa, femur, and tibia pivot axis and manually flexing each leg through its full range to confirm zero cable tension or pinching."
    ]
  },
  12: {
    time: "~20 min",
    tools: ["Robot stand / block (legs off ground)", "Laptop / SSH to Raspberry Pi 5", "Digital multimeter (recommended)", "Pimoroni Blinkt! 8-LED bar (optional, 40-pin GPIO)"],
    callout: {
      level: "danger",
      title: "STAGED POWER-UP & MANDATORY PI 5 NON-PD CONFIG",
      text: "1) Close KBT +12V WAGO lever FIRST with Pi 5 USB-C unplugged to confirm Waveshare 12V LED & zero shorts/heat. 2) Open lever, plug the 12V->5V buck's straight USB-C into Pi 5 USB-C port (native PMIC protection!), close lever to boot. 3) Add usb_max_current_enable=1 & POWER_OFF_ON_HALT=1 right after first boot! 4) Prop chassis on a block so all 6 feet hang freely during first torque-on."
    },
    actions: [
      "Visually inspect the rear snap-in WAGO 221-413 cradles at (-70, ±21): Red (+12V) isolated on left cradle, Black (GND) on right cradle, top orange levers 100% unobstructed, no stray copper strands, Waveshare mode jumper in Position B (USB-to-Serial), and Pi 5 USB-C cable STILL UNPLUGGED.",
      "Stage 1 (12V rail check): Close the KBT +12V WAGO lever. Confirm the Waveshare 12V LED lights cleanly with zero shorts or heat (if probing a USB-C breakout with a multimeter, verify steady 5.00–5.15V).",
      "Stage 2 (Pi 5 boot): Open the KBT +12V WAGO lever (power OFF), plug the KLUNOXJ buck's straight USB-C cable firmly across the short ~39 mm central corridor into the Raspberry Pi 5 USB-C power port at (+13.0, +21.3 mm) (protected by the Pi 5 native PMIC), then close the +12V WAGO lever to boot.",
      "SSH into the Raspberry Pi 5 and apply the mandatory Pi 5 OS & Power Configuration below (usb_max_current_enable=1 in /boot/firmware/config.txt so non-PD 5V power doesn't throttle the 720P USB camera + Waveshare adapter to 600 mA, plus POWER_OFF_ON_HALT=1 in EEPROM to drop halted draw from ~1.4 W to ~0.01 W), then reboot once.",
      "With the hexapod elevated on a stand, verify /dev/serial/by-id/ (or optional udev rules /dev/hexapod_servos & /dev/hexapod_cam) and run --scan to confirm all 18 STS3215 IDs (1–18) report ONLINE with 60% torque cap active.",
      "Run --calibrate (torque OFF): rest the hexapod in the flat-bench Calibration Pose (coxa 0° straight out, femur 0° horizontal, tibia -90° straight vertical down) and press Enter to save per-joint zero_tick offsets to calibration.json — eliminating the ±7.2° 25T horn tooth error for your walking policy!",
      "Slowly ramp to neutral stance (coxa 0°, femur +20°, tibia -105°), lower onto the floor, and verify total standing current is ~2.5–3.2 A (incl. ~0.76 A @ 12V for Raspberry Pi 5 + camera, safely inside the KBT 5A continuous BMS limit).",
      "Optional Pimoroni Blinkt! & Xbox Series X Tricks: seat an optional Pimoroni Blinkt! 8-LED bar onto the Raspberry Pi 5's front-facing 40-pin GPIO header (rounded corners up/outward) for live disarmed/armed/gait/battery/E-stop feedback via native Pi 5 lgpio, then launch ./run.sh (Menu to arm, B for instant E-Stop, and hold LT or RT + A/X/Y/View for choreographed tricks: Wave Hello, Play Bow, Groove Dance, and Crouch & Stretch)."
    ],
    commandsHeading: "Pi 5 OS Setup, Bus Scan & Sim-to-Real Calibration Commands",
    commands: [
      {
        title: "1) Pi 5 OS & Power Configuration (Mandatory for Non-PD 5V Buck)",
        code: `# 1. Unlock 1.6 A USB peripheral budget on non-PD 5V buck (prevents 600 mA cam/Waveshare throttle):\necho "usb_max_current_enable=1" | sudo tee -a /boot/firmware/config.txt\n\n# 2. Drop Pi 5 shutdown draw from ~1.4 W to ~0.01 W (protects KBT pack if WAGO stays closed):\nsudo rpi-eeprom-config --edit   # set POWER_OFF_ON_HALT=1, save & exit\n\n# 3. Verify persistent device paths (or pin /dev/hexapod_servos & /dev/hexapod_cam via udev) & voltage:\nls -l /dev/serial/by-id/ /dev/v4l/by-id/\nvcgencmd get_throttled          # 0x0 = healthy power & thermal margin\nsudo reboot`,
        note: "See BOM_AND_PRINT_GUIDE.md Section 3B for ready-to-copy /etc/udev/rules.d/99-hexapod.rules pinning /dev/hexapod_servos and /dev/hexapod_cam."
      },
      {
        title: "2) Verify All 18 Servo IDs, Positions & 60% Torque Cap",
        code: `# Scans IDs 1..18 across both Waveshare ports and checks position & torque cap:\nuv run hexapod-setup-servos --port {{PORT}} --scan`,
        note: "Confirm all 18 rows report ONLINE with Max Torque = 60% before calibrating."
      },
      {
        title: "3) Sim-to-Real Zeroing Calibration (Saves calibration.json)",
        code: `# Option A — Interactive per-motor zero tool (saves pi/calibration.json after each motor):\nuv run python pi/calibrate.py --port {{PORT}}\n\n# Option B — One-shot all-18 flat-bench Calibration Pose snapshot:\n#   Coxa = 0 deg (straight out), Femur = 0 deg (horizontal), Tibia = -90 deg (vertical down)\nuv run hexapod-setup-servos --port {{PORT}} --calibrate`,
        note: "Flags any servo more than ±15° off 2048 (mis-indexed 25T horn tooth). Use hexapod.setup_servos.sim_rad_to_ticks() / ticks_to_sim_rad() in your runtime."
      },
      {
        title: "4) Smooth Stand, Walk & Optional Pimoroni Blinkt! + LT/RT Tricks (On Pi 5)",
        code: `cd ~/Documents/pi\n# Test optional Pimoroni Blinkt! 8-LED bar (40-pin GPIO, BCM23/24):\n.venv/bin/python blinkt_status.py --demo\n\n# Smooth 3 s stand-up & Xbox Series X walking (LT/RT + A/X/Y/View = Tricks!):\n./stand.sh\n./run.sh`,
        note: "Optional Blinkt! lights rainbow during LT/RT tricks (Wave Hello, Play Bow, Groove Dance, Crouch & Stretch) and flashes bright red on E-Stop (B). Pass --no-leds if running without Blinkt!."
      }
    ],
    visualNote: "3D Preview: Complete assembled 18-DOF hexapod (107 parts) with the 12V→5V USB-C power & Raspberry Pi 5 control chain highlighted for final inspection."
  }
};

// Camera presets in Three.js world space (Y-up, CAD scaled by 0.01, feet on y = 0)
const CAMERA_PRESETS = {
  iso: {
    label: "Isometric",
    pos: [3.65, 2.75, 3.25],
    target: [0.05, 0.72, 0.0]
  },
  top: {
    label: "Top",
    pos: [0.05, 4.95, 0.01],
    target: [0.05, 0.85, 0.0]
  },
  front: {
    label: "Front",
    pos: [3.85, 1.05, 0.0],
    target: [0.45, 0.85, 0.0]
  },
  underside: {
    label: "Underside (Battery)",
    pos: [1.95, -1.25, 2.25],
    target: [0.0, 0.58, 0.0]
  },
  leg: {
    label: "Leg Close-Up",
    pos: [2.45, 1.55, -2.55],
    target: [1.1, 0.78, -1.0]
  },
  electronics: {
    label: "Electronics Deck",
    pos: [1.45, 2.35, 1.55],
    target: [0.05, 1.15, 0.0]
  }
};

// Servo map metadata (matches hexapod/spec.py)
const LEG_TABLE = [
  { name: "FL", port: 1, hip: "(+66, +52)", yaw: "+45°", coxa: 1, femur: 2, tibia: 3, group: "Group A" },
  { name: "ML", port: 1, hip: "(0, +66)", yaw: "+90°", coxa: 4, femur: 5, tibia: 6, group: "Group B" },
  { name: "RL", port: 1, hip: "(-66, +52)", yaw: "+135°", coxa: 7, femur: 8, tibia: 9, group: "Group A" },
  { name: "FR", port: 2, hip: "(+66, -52)", yaw: "-45°", coxa: 10, femur: 11, tibia: 12, group: "Group B" },
  { name: "MR", port: 2, hip: "(0, -66)", yaw: "-90°", coxa: 13, femur: 14, tibia: 15, group: "Group A" },
  { name: "RR", port: 2, hip: "(-66, -52)", yaw: "-135°", coxa: 16, femur: 17, tibia: 18, group: "Group B" }
];

function loadSavedUsbPort() {
  try {
    const saved = localStorage.getItem("hexapod_usb_port");
    if (saved && saved.trim()) return saved.trim();
  } catch (_) {
    // localStorage unavailable (e.g. restricted iframe/private mode)
  }
  return "/dev/ttyACM0";
}

function saveUsbPort(port) {
  try {
    localStorage.setItem("hexapod_usb_port", port);
  } catch (_) {
    // Ignore storage quota / privacy errors
  }
}

function getAllServoSlots() {
  const slots = [];
  for (const leg of LEG_TABLE) {
    const side = leg.port === 1 ? "Left" : "Right";
    slots.push({ id: leg.coxa, leg: leg.name, joint: "Coxa", port: leg.port, side, label: `${leg.name} Coxa · Port ${leg.port} (${side})` });
    slots.push({ id: leg.femur, leg: leg.name, joint: "Femur", port: leg.port, side, label: `${leg.name} Femur · Port ${leg.port} (${side})` });
    slots.push({ id: leg.tibia, leg: leg.name, joint: "Tibia", port: leg.port, side, label: `${leg.name} Tibia · Port ${leg.port} (${side})` });
  }
  slots.sort((a, b) => a.id - b.id);
  return slots;
}

const SERVO_SLOTS = getAllServoSlots();

function getActiveUsbPort() {
  const raw = (state.usbPort || "").trim();
  return raw.length > 0 ? raw : "/dev/ttyACM0";
}

function formatCommandCode(template) {
  const port = getActiveUsbPort();
  const id = Math.max(1, Math.min(18, Number(state.selectedMotorId) || 1));
  const slot = SERVO_SLOTS[id - 1] || SERVO_SLOTS[0];
  const all18 = SERVO_SLOTS.map(
    (s) =>
      `uv run hexapod-setup-servos --port ${port} --id ${String(s.id).padEnd(2, " ")}  # ${s.leg} ${s.joint.padEnd(5, " ")} (Port ${s.port} ${s.side})`
  ).join("\n");
  return String(template || "")
    .replaceAll("{{PORT}}", port)
    .replaceAll("{{ID}}", String(id))
    .replaceAll("{{MOTOR_LABEL}}", slot.label)
    .replaceAll("{{ALL_18_COMMANDS}}", all18);
}

// Application state
const state = {
  manifest: null,
  currentStep: 1,
  previousStep: 1,
  explodeFactor: 0,
  ghostFuture: false,
  autoCam: true,
  isPlaying: false,
  playTimer: null,
  selectedInstanceId: null,
  hoveredInstanceId: null,
  stepTransitionStart: 0,
  stepTransitionForward: true,
  activeCameraPreset: "iso",
  threeReady: false,
  usbPort: loadSavedUsbPort(),
  selectedMotorId: 1
};

// Three.js scene references (populated once Three.js initializes)
const gfx = {
  THREE: null,
  renderer: null,
  scene: null,
  camera: null,
  controls: null,
  robotRoot: null,
  raycaster: null,
  pointer: null,
  instances: [], // { data, mesh, basePos, explodeVec, baseColor, isMetal }
  camAnim: null,
  clock: null
};

/* ==========================================================================
   DOM Helpers & Initialization
   ========================================================================== */
const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showOverlayError(msg) {
  $("overlay-loading").style.display = "none";
  $("overlay-error").style.display = "block";
  $("overlay-error-msg").textContent = msg;
  $("viewport-overlay").classList.remove("hidden");
}

async function initApp() {
  wireNavigationTabs();
  wirePlaybackAndHudControls();

  if (window.HEXAPOD_MANIFEST) {
    state.manifest = window.HEXAPOD_MANIFEST;
  } else {
    try {
      const res = await fetch(MANIFEST_URL);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} loading ${MANIFEST_URL}`);
      }
      state.manifest = await res.json();
    } catch (err) {
      showOverlayError(`Failed to load parts_manifest.json: ${err.message}. Run \`uv run hexapod-build\` first.`);
      return;
    }
  }

  hydrateHeaderStats();
  buildStepDots();
  renderPrintableStlTab();
  renderReferenceTab();
  goToStep(1, { animateFlyIn: false, moveCamera: false });

  await initThreeViewport();
}

/* ==========================================================================
   Tabs & Static Reference Views
   ========================================================================== */
function wireNavigationTabs() {
  const buttons = document.querySelectorAll(".nav-tab");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
      if (target === "assembly" && state.threeReady) {
        requestAnimationFrame(handleResize);
      }
    });
  });
}

function hydrateHeaderStats() {
  const mb = state.manifest.mass_budget;
  const printableCount = Object.keys(state.manifest.printable_parts).length;
  $("stat-mass").textContent = `${mb.total_robot_mass_kg.toFixed(2)} kg`;
  $("stat-parts").textContent = `${printableCount} STLs / ${mb.printed_pieces_count} pcs`;
}

function renderPrintableStlTab() {
  const parts = Object.values(state.manifest.printable_parts);
  const mb = state.manifest.mass_budget;
  const maxXY = Math.max(...parts.map((p) => Math.max(p.extents_mm[0], p.extents_mm[1])));
  const allWatertight = parts.every((p) => p.watertight);

  $("stl-summary-cards").innerHTML = `
    <div class="summary-card">
      <div class="summary-card-label">Unique Printable STLs</div>
      <div class="summary-card-value">${parts.length}</div>
      <div class="summary-card-sub">${mb.printed_pieces_count} total printed pieces</div>
    </div>
    <div class="summary-card">
      <div class="summary-card-label">Total Filament Mass</div>
      <div class="summary-card-value">${mb.printed_parts_g.toFixed(1)} g</div>
      <div class="summary-card-sub">PETG/PLA+ (40% gyroid) + 95A TPU</div>
    </div>
    <div class="summary-card">
      <div class="summary-card-label">Largest Print Footprint</div>
      <div class="summary-card-value">${maxXY.toFixed(0)} mm</div>
      <div class="summary-card-sub">Fits A1 Mini / Prusa Mini (&le; 175 mm)</div>
    </div>
    <div class="summary-card">
      <div class="summary-card-label">Mesh Integrity</div>
      <div class="summary-card-value">${allWatertight ? "100% Solid" : "Check"}</div>
      <div class="summary-card-sub">Watertight 2-manifold binary STLs</div>
    </div>
  `;

  const savedChecks = loadPrintChecklistState();
  const tbody = $("stl-table-body");
  tbody.innerHTML = parts
    .map((p) => {
      const checked = savedChecks[p.part_id] ? "checked" : "";
      const dims = p.extents_mm.map((v) => v.toFixed(1)).join(" × ");
      const supBadge = p.supports.toLowerCase().includes("none")
        ? `<span class="badge badge-ok">${escapeHtml(p.supports)}</span>`
        : `<span class="badge badge-warn">${escapeHtml(p.supports)}</span>`;
      return `
        <tr>
          <td>
            <input type="checkbox" class="stl-check" data-part="${escapeHtml(p.part_id)}" ${checked}
              aria-label="Mark ${escapeHtml(p.name)} printed" style="width:16px;height:16px;accent-color:#10b981;cursor:pointer;" />
          </td>
          <td>
            <div style="display:flex;align-items:center;gap:8px;">
              <span class="swatch" style="background:${escapeHtml(p.color_hex)};margin-top:0;"></span>
              <div>
                <div style="font-weight:700;">${escapeHtml(p.name)}</div>
                <div class="mono" style="color:var(--text-secondary);">${escapeHtml(p.filename)}</div>
              </div>
            </div>
          </td>
          <td class="mono" style="font-weight:700;">&times;${p.qty}</td>
          <td class="mono">${dims}</td>
          <td class="mono">${p.mass_g.toFixed(1)} g / <strong>${p.total_mass_g.toFixed(1)} g</strong></td>
          <td>
            <div>${escapeHtml(p.material)}</div>
            <div class="mono" style="color:var(--text-secondary);">${p.infill_pct}% ${escapeHtml(p.infill_pattern)}, ${p.walls} walls, ${p.layer_height_mm} mm</div>
          </td>
          <td>
            <div style="margin-bottom:4px;">${escapeHtml(p.print_orientation)}</div>
            ${supBadge}
          </td>
          <td>
            <a class="btn btn-sm btn-primary" href="../dist/${escapeHtml(p.mesh_path)}" download="${escapeHtml(p.filename)}">
              &darr; STL
            </a>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll(".stl-check").forEach((box) => {
    box.addEventListener("change", () => {
      const current = loadPrintChecklistState();
      current[box.dataset.part] = box.checked;
      try {
        localStorage.setItem("hexapod_print_checklist_v1", JSON.stringify(current));
      } catch (_) {
        // Ignore storage errors in private mode
      }
    });
  });

  $("btn-copy-checklist").addEventListener("click", async () => {
    const text = buildChecklistText(parts);
    try {
      await navigator.clipboard.writeText(text);
      $("btn-copy-checklist").textContent = "Copied!";
      setTimeout(() => ($("btn-copy-checklist").textContent = "Copy Print Checklist"), 1800);
    } catch (_) {
      downloadTextFile("hexapod_print_checklist.txt", text);
    }
  });

  $("btn-download-checklist").addEventListener("click", () => {
    downloadTextFile("hexapod_print_checklist.txt", buildChecklistText(parts));
  });
}

function loadPrintChecklistState() {
  try {
    return JSON.parse(localStorage.getItem("hexapod_print_checklist_v1") || "{}");
  } catch (_) {
    return {};
  }
}

function buildChecklistText(parts) {
  const checks = loadPrintChecklistState();
  const lines = [
    "HEXAPOD (STS3215 18-DOF) — 3D PRINT CHECKLIST",
    "===================================================",
    `Total Unique STLs: ${parts.length} | Total Pieces: ${state.manifest.mass_budget.printed_pieces_count} | Total Filament: ${state.manifest.mass_budget.printed_parts_g.toFixed(1)} g`,
    "Profile: 0.4 mm nozzle, 0.20 mm layer height, 4 perimeters, captive hex nuts + 6x blind top-deck heat-set inserts (4x M2.5 + 2x M3) & 4x Waveshare SO-ARM101 brass standoffs",
    ""
  ];
  for (const p of parts) {
    const mark = checks[p.part_id] ? "[x]" : "[ ]";
    const dims = p.extents_mm.map((v) => v.toFixed(1)).join("x");
    lines.push(
      `${mark} ${p.filename} (x${p.qty}) — ${p.name} | ${dims} mm | ${p.total_mass_g.toFixed(1)}g | ${p.material} ${p.infill_pct}% ${p.infill_pattern} | ${p.print_orientation} | Supports: ${p.supports}`
    );
  }
  return lines.join("\n") + "\n";
}

function downloadTextFile(filename, text) {
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function renderReferenceTab() {
  const mb = state.manifest.mass_budget;
  const com = mb.assembled_com_mm;
  const clr = state.manifest.clearances_mm;

  $("ref-summary-cards").innerHTML = `
    <div class="summary-card">
      <div class="summary-card-label">Assembled Robot Mass</div>
      <div class="summary-card-value">${mb.total_robot_mass_kg.toFixed(3)} kg</div>
      <div class="summary-card-sub">${mb.total_robot_mass_g.toFixed(1)} g total</div>
    </div>
    <div class="summary-card">
      <div class="summary-card-label">Assembled Center of Mass</div>
      <div class="summary-card-value" style="font-size:16px;font-family:var(--font-mono);">[${com.map((v) => v.toFixed(1)).join(", ")}] mm</div>
      <div class="summary-card-sub">Centered within &plusmn;2 mm XY</div>
    </div>
    <div class="summary-card">
      <div class="summary-card-label">KBT 12V BMS Envelope</div>
      <div class="summary-card-value">5A / 10A</div>
      <div class="summary-card-sub">Walking draw ~3.1–4.8 A incl. Pi 5 (8.0 W) @ 60% cap</div>
    </div>
    <div class="summary-card">
      <div class="summary-card-label">Min CAD Clearances</div>
      <div class="summary-card-value">${clr.min_top_deck_electronics_gap_mm.toFixed(1)} mm</div>
      <div class="summary-card-sub">Battery-Coxa: ${clr.min_battery_to_coxa_gap_mm.toFixed(1)} mm | Coxa-Coxa: ${clr.min_coxa_servo_gap_mm.toFixed(1)} mm</div>
    </div>
  `;

  const rows = [
    ["18× Feetech STS3215 (1:345) Servos", mb.servos_18x_g],
    ["3D Printed Structure (9 STLs, 34 pcs incl. 6× 95A TPU Feet)", mb.printed_parts_g],
    ["KBT 12V 5200mAh Li-ion Pack", mb.battery_g],
    ["Aluminum Horns, Idlers & Fasteners (120× M2 Body + 144× M3×6 Horn + 6× Blind Heat-Set Inserts)", mb.horns_and_fasteners_g],
    ["Electronics (Raspberry Pi 5 + Waveshare + Buck + 2× WAGO + Camera)", mb.electronics_g],
    ["Wiring Harness (18 TTL Bus Cables + DC Pigtail + USB-C Buck Lead)", mb.wiring_and_misc_g]
  ];

  $("mass-table-body").innerHTML =
    rows
      .map(([name, g]) => {
        const pct = ((g / mb.total_robot_mass_g) * 100).toFixed(1);
        return `<tr><td>${escapeHtml(name)}</td><td class="mono">${g.toFixed(1)} g</td><td class="mono">${pct}%</td></tr>`;
      })
      .join("") +
    `<tr style="font-weight:700;background:rgba(56,189,248,0.08);">
      <td>Total Assembled Robot</td>
      <td class="mono">${mb.total_robot_mass_g.toFixed(1)} g</td>
      <td class="mono">100.0%</td>
    </tr>`;

  $("servo-table-body").innerHTML = LEG_TABLE.map((leg) => {
    const portClass = leg.port === 1 ? "badge-port1" : "badge-port2";
    const portLabel = leg.port === 1 ? "Port 1 (Left)" : "Port 2 (Right)";
    return `
      <tr>
        <td class="mono" style="font-weight:700;">${leg.name}</td>
        <td><span class="badge ${portClass}">${portLabel}</span></td>
        <td class="mono">${leg.hip}</td>
        <td class="mono">${leg.yaw}</td>
        <td class="mono"><strong>ID ${leg.coxa}</strong></td>
        <td class="mono"><strong>ID ${leg.femur}</strong></td>
        <td class="mono"><strong>ID ${leg.tibia}</strong></td>
        <td class="mono">${leg.group}</td>
      </tr>
    `;
  }).join("");
}

/* ==========================================================================
   Step Sidebar & Playback Controls
   ========================================================================== */
function buildStepDots() {
  const container = $("step-dots");
  container.innerHTML = "";
  for (let i = 1; i <= 12; i += 1) {
    const btn = document.createElement("button");
    btn.className = "step-dot";
    btn.textContent = String(i);
    btn.title = `Step ${i}: ${state.manifest.assembly_steps[i - 1]?.title || ""}`;
    btn.dataset.step = String(i);
    btn.addEventListener("click", () => {
      stopAutoPlay();
      goToStep(i);
    });
    container.appendChild(btn);
  }
}

function wirePlaybackAndHudControls() {
  $("btn-prev").addEventListener("click", () => {
    stopAutoPlay();
    if (state.currentStep > 1) goToStep(state.currentStep - 1);
  });

  $("btn-next").addEventListener("click", () => {
    stopAutoPlay();
    if (state.currentStep < 12) goToStep(state.currentStep + 1);
  });

  $("btn-play").addEventListener("click", () => {
    if (state.isPlaying) {
      stopAutoPlay();
    } else {
      startAutoPlay();
    }
  });

  const explodeSlider = $("explode-slider");
  explodeSlider.addEventListener("input", () => {
    state.explodeFactor = Number(explodeSlider.value) / 100;
    $("explode-value").textContent = `${explodeSlider.value}%`;
  });

  $("toggle-ghost").addEventListener("change", (e) => {
    state.ghostFuture = e.target.checked;
    applyStepVisuals();
  });

  $("toggle-autocam").addEventListener("change", (e) => {
    state.autoCam = e.target.checked;
  });

  document.querySelectorAll(".cam-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      animateCameraToPreset(btn.dataset.cam);
    });
  });

  $("inspector-clear").addEventListener("click", () => {
    selectInstance(null);
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
    if (e.key === "ArrowRight") {
      stopAutoPlay();
      if (state.currentStep < 12) goToStep(state.currentStep + 1);
    } else if (e.key === "ArrowLeft") {
      stopAutoPlay();
      if (state.currentStep > 1) goToStep(state.currentStep - 1);
    } else if (e.key === " ") {
      e.preventDefault();
      state.isPlaying ? stopAutoPlay() : startAutoPlay();
    } else if (e.key.toLowerCase() === "g") {
      state.ghostFuture = !state.ghostFuture;
      $("toggle-ghost").checked = state.ghostFuture;
      applyStepVisuals();
    } else if (e.key.toLowerCase() === "e") {
      const next = state.explodeFactor > 0.05 ? 0 : 65;
      explodeSlider.value = String(next);
      state.explodeFactor = next / 100;
      $("explode-value").textContent = `${next}%`;
    }
  });
}

function startAutoPlay() {
  state.isPlaying = true;
  $("btn-play").innerHTML = "&#10074;&#10074; Pause";
  if (state.currentStep >= 12) {
    goToStep(1);
  }
  state.playTimer = setInterval(() => {
    if (state.currentStep < 12) {
      goToStep(state.currentStep + 1);
    } else {
      stopAutoPlay();
    }
  }, 5500);
}

function stopAutoPlay() {
  state.isPlaying = false;
  $("btn-play").innerHTML = "&#9654; Play";
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
}

function goToStep(stepNum, opts = {}) {
  const { animateFlyIn = true, moveCamera = true } = opts;
  const clamped = Math.max(1, Math.min(12, stepNum));
  state.stepTransitionForward = clamped > state.currentStep;
  state.previousStep = state.currentStep;
  state.currentStep = clamped;
  state.stepTransitionStart = animateFlyIn ? performance.now() : 0;

  const stepInfo = state.manifest.assembly_steps[clamped - 1];
  const detail = STEP_DETAILS[clamped];

  $("step-counter").textContent = `STEP ${clamped} / 12`;
  $("step-badge").textContent = `Step ${clamped} of 12`;
  $("step-time").textContent = detail.time;
  $("step-title").textContent = stepInfo.title;
  $("step-subtitle").textContent = stepInfo.subtitle;
  $("btn-prev").disabled = clamped <= 1;
  $("btn-next").disabled = clamped >= 12;

  // Update step dots
  document.querySelectorAll(".step-dot").forEach((dot) => {
    const n = Number(dot.dataset.step);
    dot.classList.toggle("active", n === clamped);
    dot.classList.toggle("completed", n < clamped);
  });

  // Callout
  const calloutEl = $("step-callout-container");
  if (detail.callout) {
    calloutEl.innerHTML = `
      <div class="callout ${detail.callout.level}">
        <div class="callout-title">${escapeHtml(detail.callout.title)}</div>
        <div>${escapeHtml(detail.callout.text)}</div>
      </div>
    `;
  } else {
    calloutEl.innerHTML = "";
  }

  // Tools
  $("step-tools").innerHTML = detail.tools
    .map((t) => `<span class="tool-chip">${escapeHtml(t)}</span>`)
    .join("");

  // Checklist
  $("step-checklist").innerHTML = detail.actions
    .map(
      (action, idx) =>
        `<li><span class="checklist-num">${idx + 1}</span><span>${escapeHtml(action)}</span></li>`
    )
    .join("");

  // Optional runnable script / CLI command cards (e.g. Step 1 motor ID & zeroing, Step 12 scan & calibration)
  const cmdsEl = $("step-commands-container");
  if (detail.commands && detail.commands.length > 0) {
    const heading = detail.commandsHeading || "Commands & Scripts";
    const motorPickerHtml = detail.showMotorIdPicker
      ? `
        <div class="usb-port-field">
          <label for="usb-motor-id">Target Motor ID (1–18)</label>
          <select id="usb-motor-id" class="usb-port-select" aria-label="Target Motor ID">
            ${SERVO_SLOTS.map(
              (s) =>
                `<option value="${s.id}" ${s.id === state.selectedMotorId ? "selected" : ""}>ID ${s.id} — ${escapeHtml(s.label)}</option>`
            ).join("")}
          </select>
        </div>
      `
      : "";

    cmdsEl.innerHTML = `
      <div class="section-label">${escapeHtml(heading)}</div>
      <div class="usb-port-bar">
        <div class="usb-port-bar-title">USB Serial Port <span class="usb-port-badge">Updates commands live</span></div>
        <div class="usb-port-fields">
          <div class="usb-port-field">
            <label for="usb-port-input">Paste your Waveshare USB port (e.g. <code>/dev/ttyACM0</code> or <code>/dev/cu.usbmodemXXXX</code>)</label>
            <input
              id="usb-port-input"
              class="usb-port-input"
              type="text"
              spellcheck="false"
              autocomplete="off"
              placeholder="/dev/ttyACM0 or /dev/cu.usbmodemXXXX"
              value="${escapeHtml(state.usbPort)}"
            />
          </div>
          ${motorPickerHtml}
        </div>
        <div class="usb-port-presets">
          <span class="usb-preset-label">Quick fill:</span>
          <button type="button" class="usb-preset-btn" data-port="/dev/ttyACM0">/dev/ttyACM0 (Linux / Pi)</button>
          <button type="button" class="usb-preset-btn" data-port="/dev/hexapod_servos">/dev/hexapod_servos (Pi udev)</button>
          <button type="button" class="usb-preset-btn" data-port="/dev/cu.usbmodem">/dev/cu.usbmodem… (macOS)</button>
        </div>
      </div>
      <div class="cmd-block-group">
        ${detail.commands
          .map(
            (cmd, idx) => `
          <div class="cmd-card">
            <div class="cmd-card-header">
              <span class="cmd-card-title">${escapeHtml(cmd.title)}</span>
              <button class="cmd-copy-btn" type="button" data-cmd-idx="${idx}">Copy</button>
            </div>
            <pre class="cmd-code"><code data-cmd-code-idx="${idx}">${escapeHtml(formatCommandCode(cmd.code))}</code></pre>
            ${cmd.note ? `<div class="cmd-note">${escapeHtml(cmd.note)}</div>` : ""}
          </div>
        `
          )
          .join("")}
      </div>
    `;

    const refreshRenderedCommands = () => {
      cmdsEl.querySelectorAll("code[data-cmd-code-idx]").forEach((codeEl) => {
        const idx = Number(codeEl.dataset.cmdCodeIdx);
        const tpl = detail.commands[idx]?.code || "";
        codeEl.textContent = formatCommandCode(tpl);
      });
    };

    const portInput = cmdsEl.querySelector("#usb-port-input");
    if (portInput) {
      portInput.addEventListener("input", () => {
        state.usbPort = portInput.value;
        saveUsbPort(getActiveUsbPort());
        refreshRenderedCommands();
      });
    }

    const motorSelect = cmdsEl.querySelector("#usb-motor-id");
    if (motorSelect) {
      motorSelect.addEventListener("change", () => {
        state.selectedMotorId = Number(motorSelect.value) || 1;
        refreshRenderedCommands();
      });
    }

    cmdsEl.querySelectorAll(".usb-preset-btn").forEach((presetBtn) => {
      presetBtn.addEventListener("click", () => {
        const val = presetBtn.dataset.port || "/dev/ttyACM0";
        state.usbPort = val;
        if (portInput) {
          portInput.value = val;
          portInput.focus();
          portInput.setSelectionRange(val.length, val.length);
        }
        saveUsbPort(getActiveUsbPort());
        refreshRenderedCommands();
      });
    });

    cmdsEl.querySelectorAll(".cmd-copy-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const idx = Number(btn.dataset.cmdIdx);
        const text = formatCommandCode(detail.commands[idx]?.code || "");
        try {
          await navigator.clipboard.writeText(text);
          btn.textContent = "Copied!";
          setTimeout(() => {
            btn.textContent = "Copy";
          }, 1500);
        } catch (_) {
          btn.textContent = "Select & Copy";
        }
      });
    });
  } else {
    cmdsEl.innerHTML = "";
  }

  // Parts added in this step (grouped by part_id)
  const stepInstances = state.manifest.assembly_instances.filter(
    (inst) => inst.assembly_step === clamped
  );
  const partsHeading = $("step-parts-heading");
  const partsList = $("step-parts-list");

  if (stepInstances.length === 0) {
    partsHeading.textContent = "3D Focus & Verification Scope";
    partsList.innerHTML = `
      <div class="callout info" style="margin-bottom:0;">
        ${escapeHtml(detail.visualNote || "All mechanical sub-assemblies are displayed in the 3D viewport.")}
      </div>
    `;
  } else {
    partsHeading.textContent = `Parts Installed in Step ${clamped} (${stepInstances.length} items)`;
    const grouped = new Map();
    for (const inst of stepInstances) {
      const key = inst.part_id;
      if (!grouped.has(key)) {
        grouped.set(key, {
          part_id: inst.part_id,
          sample: inst,
          count: 0,
          servoIds: []
        });
      }
      const g = grouped.get(key);
      g.count += 1;
      if (inst.servo_id != null) g.servoIds.push(inst.servo_id);
    }

    partsList.innerHTML = Array.from(grouped.values())
      .map((g) => {
        const metaPart =
          state.manifest.printable_parts[g.part_id] ||
          state.manifest.hardware_parts[g.part_id];
        const title = metaPart ? metaPart.name : g.sample.label;
        const idNote =
          g.servoIds.length > 0
            ? `IDs: ${[...new Set(g.servoIds)].sort((a, b) => a - b).join(", ")} · `
            : "";
        return `
          <div class="step-part-item" data-instance-id="${escapeHtml(g.sample.instance_id)}">
            <div class="step-part-left">
              <span class="swatch" style="background:${escapeHtml(g.sample.color_hex)};"></span>
              <div>
                <div class="step-part-name">${escapeHtml(title)}</div>
                <div class="step-part-meta">${escapeHtml(idNote)}${escapeHtml(g.sample.fasteners)}</div>
              </div>
            </div>
            <span class="qty-badge">&times;${g.count}</span>
          </div>
        `;
      })
      .join("");

    partsList.querySelectorAll(".step-part-item").forEach((el) => {
      el.addEventListener("click", () => {
        selectInstance(el.dataset.instanceId);
      });
    });
  }

  $("step-content").scrollTop = 0;

  if (state.threeReady) {
    applyStepVisuals();
    if (moveCamera && state.autoCam && stepInfo.camera_preset) {
      animateCameraToPreset(stepInfo.camera_preset);
    }
  }
}

/* ==========================================================================
   Three.js 3D Scene Setup & STL Loader
   ========================================================================== */
function base64ToArrayBuffer(b64) {
  const binaryString = window.atob(b64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes.buffer;
}

async function loadThreeModules() {
  try {
    // esm.sh rewrites bare 'three' specifiers to full HTTPS URLs so dynamic import()
    // works cleanly on local file:// pages without relying on importmap resolution.
    const [threeMod, orbitMod, stlMod] = await Promise.all([
      import("https://esm.sh/three@0.169.0"),
      import("https://esm.sh/three@0.169.0/examples/jsm/controls/OrbitControls.js"),
      import("https://esm.sh/three@0.169.0/examples/jsm/loaders/STLLoader.js")
    ]);
    return {
      THREE: threeMod,
      OrbitControls: orbitMod.OrbitControls,
      STLLoader: stlMod.STLLoader
    };
  } catch (_) {
    // Fallback to jsDelivr via importmap
    const [threeMod, orbitMod, stlMod] = await Promise.all([
      import("three"),
      import("three/addons/controls/OrbitControls.js"),
      import("three/addons/loaders/STLLoader.js")
    ]);
    return {
      THREE: threeMod,
      OrbitControls: orbitMod.OrbitControls,
      STLLoader: stlMod.STLLoader
    };
  }
}

async function initThreeViewport() {
  let THREE;
  let OrbitControls;
  let STLLoader;

  try {
    $("load-status").textContent = "Loading Three.js modules...";
    ({ THREE, OrbitControls, STLLoader } = await loadThreeModules());
  } catch (err) {
    showOverlayError(
      `Could not load Three.js from CDN (${err.message}). Check internet connectivity or reload.`
    );
    return;
  }

  const canvas = $("viewport-canvas");
  const container = $("viewport-wrap");

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance"
    });
  } catch (err) {
    showOverlayError(`WebGL initialization failed: ${err.message}`);
    return;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(container.clientWidth, container.clientHeight, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;

  const scene = new THREE.Scene();

  const camera = new THREE.PerspectiveCamera(
    38,
    Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
    0.05,
    100
  );
  const iso = CAMERA_PRESETS.iso;
  camera.position.set(...iso.pos);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.target.set(...iso.target);
  controls.minDistance = 0.7;
  controls.maxDistance = 12.0;
  controls.maxPolarAngle = Math.PI * 0.94;
  controls.addEventListener("start", () => {
    // User grabbed orbit controls — cancel automated camera lerp
    gfx.camAnim = null;
  });

  // Clean studio lighting (Hemisphere + Key + Rim + Cool Fill)
  const hemiLight = new THREE.HemisphereLight(0xe2f1ff, 0x1e293b, 0.95);
  hemiLight.position.set(0, 8, 0);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.85);
  keyLight.position.set(4.5, 6.5, 4.0);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 20;
  const d = 3.2;
  keyLight.shadow.camera.left = -d;
  keyLight.shadow.camera.right = d;
  keyLight.shadow.camera.top = d;
  keyLight.shadow.camera.bottom = -d;
  keyLight.shadow.bias = -0.0005;
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.78);
  rimLight.position.set(-4.5, 3.2, -4.0);
  scene.add(rimLight);

  const bottomFill = new THREE.DirectionalLight(0x94a3b8, 0.35);
  bottomFill.position.set(0.5, -4.0, 1.5);
  scene.add(bottomFill);

  // Subtle shadow-receiving ground plane + engineering grid at y = 0
  const groundGeo = new THREE.PlaneGeometry(18, 18);
  const groundMat = new THREE.ShadowMaterial({ opacity: 0.34 });
  const groundMesh = new THREE.Mesh(groundGeo, groundMat);
  groundMesh.rotation.x = -Math.PI / 2;
  groundMesh.position.y = -0.001;
  groundMesh.receiveShadow = true;
  scene.add(groundMesh);

  const gridMajor = new THREE.GridHelper(8, 16, 0x334155, 0x1a263b);
  gridMajor.position.y = 0;
  scene.add(gridMajor);

  // Robot root: converts CAD Right-Handed Z-Up (mm) -> Three.js Y-Up (100 mm = 1 unit)
  // Neutral feet sit at z_cad = neutral_foot_ground_z_mm (-80.911 mm) -> y_world = 0.0
  const robotRoot = new THREE.Group();
  robotRoot.rotation.x = -Math.PI / 2;
  robotRoot.scale.setScalar(CAD_SCALE);
  const footGroundZ = state.manifest.coordinate_convention.neutral_foot_ground_z_mm || -80.911;
  robotRoot.position.y = -footGroundZ * CAD_SCALE;
  scene.add(robotRoot);

  // Subtle origin axes helper inside robotRoot (40 mm length)
  const axesHelper = new THREE.AxesHelper(45);
  axesHelper.material.transparent = true;
  axesHelper.material.opacity = 0.4;
  robotRoot.add(axesHelper);

  gfx.THREE = THREE;
  gfx.renderer = renderer;
  gfx.scene = scene;
  gfx.camera = camera;
  gfx.controls = controls;
  gfx.robotRoot = robotRoot;
  gfx.raycaster = new THREE.Raycaster();
  gfx.pointer = new THREE.Vector2(-99, -99);
  gfx.clock = new THREE.Clock();

  // Load every unique STL once from in-memory window.HEXAPOD_STLS (zero fetch on file://),
  // falling back to ../dist/ HTTP loading only if bundle_data.js is absent.
  const uniquePaths = [
    ...new Set(state.manifest.assembly_instances.map((inst) => inst.mesh_path))
  ];
  const loader = new STLLoader();
  const geometryCache = new Map();
  const bundledStls = window.HEXAPOD_STLS || null;
  let loaded = 0;

  try {
    await Promise.all(
      uniquePaths.map((relPath) => {
        if (bundledStls && typeof bundledStls[relPath] === "string") {
          const geom = loader.parse(base64ToArrayBuffer(bundledStls[relPath]));
          geom.computeVertexNormals();
          geometryCache.set(relPath, geom);
          loaded += 1;
          const pct = Math.round((loaded / uniquePaths.length) * 100);
          $("load-progress").style.width = `${pct}%`;
          $("load-status").textContent = `Loaded ${loaded}/${uniquePaths.length}: ${relPath}`;
          return Promise.resolve();
        }
        return new Promise((resolve, reject) => {
          loader.load(
            `../dist/${relPath}`,
            (geom) => {
              geom.computeVertexNormals();
              geometryCache.set(relPath, geom);
              loaded += 1;
              const pct = Math.round((loaded / uniquePaths.length) * 100);
              $("load-progress").style.width = `${pct}%`;
              $("load-status").textContent = `Loaded ${loaded}/${uniquePaths.length}: ${relPath}`;
              resolve();
            },
            undefined,
            (err) => reject(new Error(`Failed to load ../dist/${relPath}: ${err?.message || err}`))
          );
        });
      })
    );
  } catch (err) {
    showOverlayError(err.message);
    return;
  }

  // Instantiate all 107 assembly instances with exact manifest transforms
  for (const inst of state.manifest.assembly_instances) {
    const geom = geometryCache.get(inst.mesh_path);
    const isHorn = inst.part_id === "sts3215_horn";
    const isPrinted = inst.category === "printed";
    const baseColor = new THREE.Color(inst.color_hex || "#64748b");

    const mat = new THREE.MeshStandardMaterial({
      color: baseColor.clone(),
      roughness: isHorn ? 0.26 : isPrinted ? 0.48 : 0.4,
      metalness: isHorn ? 0.82 : isPrinted ? 0.08 : 0.22,
      transparent: false,
      opacity: 1.0
    });

    const mesh = new THREE.Mesh(geom, mat);
    mesh.name = inst.instance_id;
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    const basePos = new THREE.Vector3(...inst.position_mm);
    const explodeVec = new THREE.Vector3(...inst.explode_dir_mm);
    const [qx, qy, qz, qw] = inst.quaternion_xyzw;

    mesh.position.copy(basePos);
    mesh.quaternion.set(qx, qy, qz, qw);
    mesh.userData = { instanceId: inst.instance_id, data: inst };

    robotRoot.add(mesh);
    gfx.instances.push({
      data: inst,
      mesh,
      basePos,
      explodeVec,
      baseColor
    });
  }

  state.threeReady = true;
  $("viewport-overlay").classList.add("hidden");

  wireViewportPointerEvents(canvas);
  window.addEventListener("resize", handleResize);

  applyStepVisuals();
  animateLoop();
}

/* ==========================================================================
   Step Visibility, Active Highlighting & Animated Fly-In
   ========================================================================== */
const POWER_CHAIN_PARTS = new Set([
  "kbt_battery",
  "wago_221",
  "buck_converter",
  "waveshare_adapter",
  "rpi5"
]);

function isHighlightedInStep(instData, step) {
  if (step === 1) {
    return instData.part_id === "sts3215_servo" || instData.part_id === "waveshare_adapter";
  }
  if (step === 12) {
    return POWER_CHAIN_PARTS.has(instData.part_id);
  }
  return instData.assembly_step === step;
}

function applyStepVisuals() {
  if (!state.threeReady) return;
  const step = state.currentStep;

  for (const item of gfx.instances) {
    const { data, mesh, baseColor } = item;
    const mat = mesh.material;

    let visible = true;
    let ghost = false;
    let activeHighlight = false;

    if (step === 1) {
      activeHighlight = isHighlightedInStep(data, 1);
      ghost = !activeHighlight;
      visible = true;
    } else if (step === 12) {
      visible = true;
      activeHighlight = isHighlightedInStep(data, 12);
    } else {
      if (data.assembly_step < step) {
        visible = true;
      } else if (data.assembly_step === step) {
        visible = true;
        activeHighlight = true;
      } else {
        visible = state.ghostFuture;
        ghost = state.ghostFuture;
      }
    }

    const isSelected = data.instance_id === state.selectedInstanceId;
    const isHovered = data.instance_id === state.hoveredInstanceId;

    mesh.visible = visible;
    mesh.userData.isGhost = ghost;

    if (ghost) {
      mat.color.setHex(0x64748b);
      mat.emissive.setHex(0x000000);
      mat.emissiveIntensity = 0;
      mat.transparent = true;
      mat.opacity = 0.14;
      mat.depthWrite = false;
      mesh.castShadow = false;
    } else {
      mat.color.copy(baseColor);
      mat.transparent = false;
      mat.opacity = 1.0;
      mat.depthWrite = true;
      mesh.castShadow = true;

      if (isSelected) {
        mat.emissive.setHex(0x38bdf8);
        mat.emissiveIntensity = 0.62;
      } else if (isHovered) {
        mat.emissive.setHex(0x7dd3fc);
        mat.emissiveIntensity = 0.35;
      } else if (activeHighlight) {
        mat.emissive.setHex(step === 12 ? 0x10b981 : 0x0ea5e9);
        mat.emissiveIntensity = step === 12 ? 0.38 : 0.42;
      } else {
        mat.emissive.setHex(0x000000);
        mat.emissiveIntensity = 0;
      }
    }
    mat.needsUpdate = true;
  }
}

/* ==========================================================================
   Camera Presets & Smooth Transitions
   ========================================================================== */
function animateCameraToPreset(presetKey) {
  const preset = CAMERA_PRESETS[presetKey];
  if (!preset || !state.threeReady) return;

  state.activeCameraPreset = presetKey;
  document.querySelectorAll(".cam-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.cam === presetKey);
  });

  const THREE = gfx.THREE;
  gfx.camAnim = {
    startPos: gfx.camera.position.clone(),
    endPos: new THREE.Vector3(...preset.pos),
    startTarget: gfx.controls.target.clone(),
    endTarget: new THREE.Vector3(...preset.target),
    startTime: performance.now(),
    duration: 620
  };
}

/* ==========================================================================
   Hover & Click Part Inspector
   ========================================================================== */
function wireViewportPointerEvents(canvas) {
  let pointerDownPos = { x: 0, y: 0 };

  canvas.addEventListener("pointerdown", (e) => {
    pointerDownPos = { x: e.clientX, y: e.clientY };
  });

  canvas.addEventListener("pointermove", (e) => {
    const rect = canvas.getBoundingClientRect();
    gfx.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    gfx.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

    const hit = raycastVisibleParts();
    const tooltip = $("hover-tooltip");

    if (hit) {
      const inst = hit.object.userData.data;
      if (state.hoveredInstanceId !== inst.instance_id) {
        state.hoveredInstanceId = inst.instance_id;
        applyStepVisuals();
      }
      canvas.style.cursor = "pointer";
      tooltip.style.display = "block";
      tooltip.style.left = `${Math.min(rect.width - 230, e.clientX - rect.left + 14)}px`;
      tooltip.style.top = `${Math.max(10, e.clientY - rect.top - 10)}px`;
      tooltip.innerHTML = `${escapeHtml(inst.label)}<small>Step ${inst.assembly_step} · ${inst.mass_g.toFixed(1)} g · Click to inspect</small>`;
    } else {
      if (state.hoveredInstanceId !== null) {
        state.hoveredInstanceId = null;
        applyStepVisuals();
      }
      canvas.style.cursor = "grab";
      tooltip.style.display = "none";
    }
  });

  canvas.addEventListener("pointerleave", () => {
    $("hover-tooltip").style.display = "none";
    if (state.hoveredInstanceId !== null) {
      state.hoveredInstanceId = null;
      applyStepVisuals();
    }
  });

  canvas.addEventListener("pointerup", (e) => {
    const dx = e.clientX - pointerDownPos.x;
    const dy = e.clientY - pointerDownPos.y;
    if (Math.hypot(dx, dy) > 5) return; // Ignore orbit drag

    const hit = raycastVisibleParts();
    if (hit) {
      selectInstance(hit.object.userData.data.instance_id);
    }
  });
}

function raycastVisibleParts() {
  if (!state.threeReady) return null;
  gfx.raycaster.setFromCamera(gfx.pointer, gfx.camera);
  const candidates = gfx.instances
    .filter((i) => i.mesh.visible && !i.mesh.userData.isGhost)
    .map((i) => i.mesh);
  const hits = gfx.raycaster.intersectObjects(candidates, false);
  return hits.length > 0 ? hits[0] : null;
}

function selectInstance(instanceId) {
  state.selectedInstanceId = instanceId;
  applyStepVisuals();

  if (!instanceId) {
    $("inspector-kicker").textContent = "Part Inspector";
    $("inspector-title").textContent = "Click or hover any part";
    $("inspector-grid").innerHTML = `
      <span class="inspector-key">Tip</span>
      <span class="inspector-val">Orbit with left-drag, pan with right-drag, zoom with scroll. Click any part to inspect fasteners &amp; weight.</span>
    `;
    $("inspector-actions").innerHTML = "";
    return;
  }

  const inst = state.manifest.assembly_instances.find((i) => i.instance_id === instanceId);
  if (!inst) return;
  const catalogPart =
    state.manifest.printable_parts[inst.part_id] ||
    state.manifest.hardware_parts[inst.part_id];

  const dims = catalogPart
    ? catalogPart.extents_mm.map((v) => v.toFixed(1)).join(" × ") + " mm"
    : "—";

  $("inspector-kicker").textContent = `${inst.category.toUpperCase()} · STEP ${inst.assembly_step}`;
  $("inspector-title").textContent = inst.label;

  const rows = [
    ["Material", inst.material],
    ["Weight", `${inst.mass_g.toFixed(1)} g`],
    ["Dimensions", dims],
    ["Fasteners", inst.fasteners]
  ];
  if (inst.leg) rows.push(["Leg", inst.leg]);
  if (inst.servo_id != null) rows.push(["Servo ID", `ID ${inst.servo_id} (STS3215)`]);

  $("inspector-grid").innerHTML = rows
    .map(
      ([k, v]) =>
        `<span class="inspector-key">${escapeHtml(k)}</span><span class="inspector-val">${escapeHtml(v)}</span>`
    )
    .join("");

  if (inst.category === "printed" && catalogPart) {
    $("inspector-actions").innerHTML = `
      <a class="btn btn-sm btn-primary" href="../dist/${escapeHtml(catalogPart.mesh_path)}" download="${escapeHtml(catalogPart.filename)}">
        &darr; Download ${escapeHtml(catalogPart.filename)}
      </a>
    `;
  } else {
    $("inspector-actions").innerHTML = "";
  }
}

/* ==========================================================================
   Render & Animation Loop
   ========================================================================== */
function handleResize() {
  if (!state.threeReady) return;
  const container = $("viewport-wrap");
  const w = Math.max(1, container.clientWidth);
  const h = Math.max(1, container.clientHeight);
  gfx.camera.aspect = w / h;
  gfx.camera.updateProjectionMatrix();
  gfx.renderer.setSize(w, h, false);
}

function easeOutCubic(t) {
  return 1 - Math.pow(1 - t, 3);
}

function animateLoop() {
  requestAnimationFrame(animateLoop);
  if (!state.threeReady) return;

  const now = performance.now();

  // Smooth camera preset transition
  if (gfx.camAnim) {
    const t = Math.min(1, (now - gfx.camAnim.startTime) / gfx.camAnim.duration);
    const k = easeOutCubic(t);
    gfx.camera.position.lerpVectors(gfx.camAnim.startPos, gfx.camAnim.endPos, k);
    gfx.controls.target.lerpVectors(gfx.camAnim.startTarget, gfx.camAnim.endTarget, k);
    if (t >= 1) gfx.camAnim = null;
  }

  // Smooth per-part explode offset + active-step animated fly-in
  const flyElapsed = state.stepTransitionStart ? now - state.stepTransitionStart : 9999;
  const flyDuration = 680;
  const flyT = Math.min(1, flyElapsed / flyDuration);
  const flyRemaining = state.stepTransitionForward ? 1 - easeOutCubic(flyT) : 0;
  const pulse = 0.5 + 0.5 * Math.sin(now * 0.0045);

  for (const item of gfx.instances) {
    const { data, mesh, basePos, explodeVec } = item;
    if (!mesh.visible) continue;

    let extraFactor = state.explodeFactor;
    if (data.assembly_step === state.currentStep && flyRemaining > 0.001) {
      extraFactor += flyRemaining * 1.15;
    }

    mesh.position.set(
      basePos.x + explodeVec.x * extraFactor,
      basePos.y + explodeVec.y * extraFactor,
      basePos.z + explodeVec.z * extraFactor
    );

    // Subtle breathing glow on active step parts (when not selected)
    if (
      !mesh.userData.isGhost &&
      data.instance_id !== state.selectedInstanceId &&
      data.instance_id !== state.hoveredInstanceId &&
      isHighlightedInStep(data, state.currentStep)
    ) {
      mesh.material.emissiveIntensity = 0.24 + pulse * 0.26;
    }
  }

  gfx.controls.update();
  gfx.renderer.render(gfx.scene, gfx.camera);
}

// Kick off
initApp();
