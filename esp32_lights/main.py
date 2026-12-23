# QpulsE lights (MicroPython): same behaviour as esp32_lights.ino.
# Polls the QpulsE server and lights red (Critical), blue (Warning) or green (Normal).
# Wiring: GPIO 25 red, GPIO 26 blue, GPIO 27 green, each through 220 ohm to the LED, LED to GND.
import network
import time
from machine import PWM, Pin
try:
    import requests
except ImportError:
    import urequests as requests

from wifi_config import SERVER, WIFI_PASS, WIFI_SSID  # copy wifi_config.example.py
COMMON_ANODE = False  # True if the RGB LED's common leg goes to 3V3
POLL_MS = 300

LEDS = {"red": Pin(25, Pin.OUT), "blue": Pin(26, Pin.OUT), "green": Pin(27, Pin.OUT)}
# Buzzer on GPIO 33 beeps while the state is Warning.
# Active buzzer (sounds on plain power, usually sealed with a sticker): BUZZER_PASSIVE = False.
# Passive buzzer (silent on plain power, open green board underneath): BUZZER_PASSIVE = True.
BUZZER_PASSIVE = False
BUZZER_HZ = 2000  # passive buzzer tone; 2-4 kHz is loudest for most
if BUZZER_PASSIVE:
    _bz = PWM(Pin(33), freq=BUZZER_HZ, duty_u16=0)
else:
    _bz = Pin(33, Pin.OUT, value=0)


def buzz(on):
    if BUZZER_PASSIVE:
        _bz.duty_u16(32768 if on else 0)
    else:
        _bz.value(1 if on else 0)


def show(colour):
    for name, pin in LEDS.items():
        pin.value((colour in (name, "all")) != COMMON_ANODE)


show("all")  # lamp test: all three on for 1 s at power-up, plus a short beep
buzz(True)
time.sleep_ms(200)
buzz(False)
time.sleep_ms(800)
show("off")

wlan = network.WLAN(network.STA_IF)
wlan.active(True)
try:
    wlan.config(pm=wlan.PM_NONE)  # Wi-Fi power saving adds up to ~1 s of lag per request
except (AttributeError, ValueError):
    pass
last = None
misses = 0
beep = False
while True:
    if not wlan.isconnected():
        show("off")
        buzz(False)
        print("Wi-Fi connecting...")
        try:
            wlan.connect(WIFI_SSID, WIFI_PASS)
        except OSError:
            pass
        for _ in range(20):
            if wlan.isconnected():
                print("IP:", wlan.ifconfig()[0])
                break
            time.sleep_ms(500)
        continue
    try:
        r = requests.get(SERVER, timeout=2)
        ok = r.status_code == 200
        reply = r.text.strip()
        r.close()
    except Exception:
        ok = False
    if ok:
        colour, misses = reply, 0
    else:
        misses += 1
        if misses < 3:  # ride out one slow reply; 3 misses in a row = server down -> lights off
            time.sleep_ms(POLL_MS)
            continue
        colour = "off"
    show(colour)
    beep = (not beep) if colour == "blue" else False  # Warning: on/off every poll (~0.3-0.5 s)
    buzz(beep)
    if colour != last:
        print("light:", colour)
        last = colour
    time.sleep_ms(POLL_MS)
