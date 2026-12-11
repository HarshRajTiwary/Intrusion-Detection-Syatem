#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LoRa Person Transmitter for SX1278 / RA-02 (433 MHz) on Raspberry Pi 5 & NVIDIA Jetson.

Transmits cumulative intruder counts to handheld monitoring devices via bit-banged SPI.
Expected payload format: 2-digit ASCII ("00" to "99") every 2-3 seconds.
Supports Jetson.GPIO (Jetson), rpi-lgpio / RPi.GPIO (Pi 5 & Pi 4), and lgpio fallback.
"""
from __future__ import annotations

import logging
from pathlib import Path
import threading
import time
from typing import Any, Optional

try:
    import Jetson.GPIO as _JETSON_GPIO  # type: ignore
except Exception:
    _JETSON_GPIO = None

try:
    import RPi.GPIO as _RPI_GPIO  # type: ignore
except Exception:
    _RPI_GPIO = None

try:
    import lgpio as _LGPIO  # type: ignore
except Exception:
    _LGPIO = None

GPIO: Any = _JETSON_GPIO or _RPI_GPIO
_GPIO_AVAILABLE = GPIO is not None or (_LGPIO is not None)

# 40-pin physical BOARD header -> BCM GPIO number (Raspberry Pi 5 / Pi 4 / Jetson compatible)
_BOARD_TO_BCM: dict[int, int] = {
    3: 2, 5: 3, 7: 4, 8: 14, 10: 15, 11: 17, 12: 18, 13: 27, 15: 22,
    16: 23, 18: 24, 19: 10, 21: 9, 22: 25, 23: 11, 24: 8, 26: 7,
    29: 5, 31: 6, 32: 12, 33: 13, 35: 19, 36: 16, 37: 26, 38: 20, 40: 21,
}


class _LgpioAdapter:
    """Minimal BOARD-mode GPIO adapter over lgpio for Raspberry Pi 5 RP1 gpiochip."""

    BOARD = 10
    OUT = 0
    IN = 1
    LOW = 0
    HIGH = 1

    def __init__(self) -> None:
        self._chip_handle: Optional[int] = None
        self._claimed_bcms: list[int] = []

    def setwarnings(self, flag: bool) -> None:
        pass

    def setmode(self, mode: int) -> None:
        if self._chip_handle is not None:
            return
        # Pi 5 RP1 GPIO header is typically gpiochip4 (older 6.6) or gpiochip0 (newer kernels)
        for chip_idx in (4, 0, 1, 2, 3):
            try:
                h = _LGPIO.gpiochip_open(chip_idx)
                info = _LGPIO.gpio_get_chip_info(h)
                label = str(info[2]).lower() if len(info) > 2 else ""
                if "rp1" in label or "brcm" in label or "pinctrl" in label or chip_idx in (4, 0):
                    self._chip_handle = h
                    return
                _LGPIO.gpiochip_close(h)
            except Exception:
                continue
        raise RuntimeError("No accessible gpiochip found for lgpio")

    def _to_bcm(self, board_pin: int) -> int:
        if board_pin not in _BOARD_TO_BCM:
            raise ValueError(f"Physical BOARD pin {board_pin} is not a user GPIO pin")
        return _BOARD_TO_BCM[board_pin]

    def setup(self, pin: int, direction: int, initial: int = 0) -> None:
        if self._chip_handle is None:
            self.setmode(self.BOARD)
        bcm = self._to_bcm(pin)
        if direction == self.OUT:
            _LGPIO.gpio_claim_output(self._chip_handle, bcm, int(bool(initial)))
        else:
            _LGPIO.gpio_claim_input(self._chip_handle, bcm)
        if bcm not in self._claimed_bcms:
            self._claimed_bcms.append(bcm)

    def output(self, pin: int, value: int) -> None:
        if self._chip_handle is not None:
            _LGPIO.gpio_write(self._chip_handle, self._to_bcm(pin), int(bool(value)))

    def input(self, pin: int) -> int:
        if self._chip_handle is not None:
            return int(_LGPIO.gpio_read(self._chip_handle, self._to_bcm(pin)))
        return 0

    def cleanup(self, pins: Any = None) -> None:
        if self._chip_handle is not None:
            for bcm in self._claimed_bcms:
                try:
                    _LGPIO.gpio_free(self._chip_handle, bcm)
                except Exception:
                    pass
            try:
                _LGPIO.gpiochip_close(self._chip_handle)
            except Exception:
                pass
            self._chip_handle = None
            self._claimed_bcms.clear()


class LoRaPersonTransmitter:
    """Non-blocking SX1278 LoRa transmitter broadcasting intruder telemetry."""

    # Jetson BOARD physical pin numbers
    DEFAULT_PIN_SCK  = 23
    DEFAULT_PIN_MOSI = 37
    DEFAULT_PIN_MISO = 22
    DEFAULT_PIN_CS   = 24
    DEFAULT_PIN_RST  = 18

    # SX1278 Registers & Modes
    REG_FIFO              = 0x00
    REG_OP_MODE           = 0x01
    REG_FRF_MSB           = 0x06
    REG_FRF_MID           = 0x07
    REG_FRF_LSB           = 0x08
    REG_PA_CONFIG         = 0x09
    REG_LNA               = 0x0C
    REG_FIFO_ADDR_PTR     = 0x0D
    REG_FIFO_TX_BASE_ADDR = 0x0E
    REG_FIFO_RX_BASE_ADDR = 0x0F
    REG_IRQ_FLAGS         = 0x12
    REG_MODEM_CONFIG1     = 0x1D
    REG_MODEM_CONFIG2     = 0x1E
    REG_MODEM_CONFIG3     = 0x26
    REG_PREAMBLE_MSB      = 0x20
    REG_PREAMBLE_LSB      = 0x21
    REG_PAYLOAD_LENGTH    = 0x22
    REG_SYNC_WORD         = 0x39
    REG_VERSION           = 0x42

    IRQ_TX_DONE_MASK      = 0x08

    MODE_LONG_RANGE_MODE  = 0x80
    MODE_SLEEP            = 0x00
    MODE_STDBY            = 0x01
    MODE_TX               = 0x03

    def __init__(
        self,
        pin_sck: int = DEFAULT_PIN_SCK,
        pin_mosi: int = DEFAULT_PIN_MOSI,
        pin_miso: int = DEFAULT_PIN_MISO,
        pin_cs: int = DEFAULT_PIN_CS,
        pin_rst: int = DEFAULT_PIN_RST,
        frequency_hz: int = 433000000,
        interval: float = 3.0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.pin_sck = pin_sck
        self.pin_mosi = pin_mosi
        self.pin_miso = pin_miso
        self.pin_cs = pin_cs
        self.pin_rst = pin_rst
        self.frequency_hz = frequency_hz
        self.interval = interval
        self.logger = logger or logging.getLogger(__name__)

        self.latest_count = 0
        self._count_lock = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.is_ready = False
        self._gpio_initialized = False
        self._gpio: Any = None

    def _setup_gpio(self) -> bool:
        candidates: list[tuple[str, Any]] = []
        if Path("/etc/nv_tegra_release").is_file() and _JETSON_GPIO is not None:
            candidates.append(("Jetson.GPIO", _JETSON_GPIO))
        if GPIO is not None and GPIO is not _JETSON_GPIO:
            candidates.append(("RPi.GPIO", GPIO))
        if _JETSON_GPIO is not None and ("Jetson.GPIO", _JETSON_GPIO) not in candidates:
            candidates.append(("Jetson.GPIO", _JETSON_GPIO))
        if _RPI_GPIO is not None and all(b is not _RPI_GPIO for _, b in candidates):
            candidates.append(("RPi.GPIO", _RPI_GPIO))
        if _LGPIO is not None:
            candidates.append(("lgpio", _LgpioAdapter()))

        if not candidates and not _GPIO_AVAILABLE:
            self.logger.warning("[LoRa] GPIO backend (rpi-lgpio / lgpio / Jetson.GPIO) not available. Operating in simulation mode.")
            return False

        last_err: Optional[Exception] = None
        for label, backend in candidates:
            try:
                backend.setwarnings(False)
                backend.setmode(backend.BOARD)
                backend.setup(self.pin_sck,  backend.OUT, initial=backend.LOW)
                backend.setup(self.pin_mosi, backend.OUT, initial=backend.LOW)
                backend.setup(self.pin_miso, backend.IN)
                backend.setup(self.pin_cs,   backend.OUT, initial=backend.HIGH)
                backend.setup(self.pin_rst,  backend.OUT, initial=backend.HIGH)
                self._gpio = backend
                self._gpio_initialized = True
                self.logger.info("[LoRa] GPIO initialized using %s (BOARD pins SCK=%d MOSI=%d MISO=%d CS=%d RST=%d)",
                                 label, self.pin_sck, self.pin_mosi, self.pin_miso, self.pin_cs, self.pin_rst)
                return True
            except Exception as exc:
                last_err = exc
                try:
                    backend.cleanup()
                except Exception:
                    pass

        self.logger.warning("[LoRa] Failed to initialize GPIO (%s). Operating in simulation mode.", last_err)
        return False

    def _spi_byte(self, data: int) -> int:
        gpio = self._gpio or GPIO
        if not self._gpio_initialized or gpio is None:
            return 0
        result = 0
        for i in range(8):
            if data & (0x80 >> i):
                gpio.output(self.pin_mosi, gpio.HIGH)
            else:
                gpio.output(self.pin_mosi, gpio.LOW)

            gpio.output(self.pin_sck, gpio.HIGH)
            time.sleep(0.00001)

            result <<= 1
            if gpio.input(self.pin_miso):
                result |= 1

            gpio.output(self.pin_sck, gpio.LOW)
            time.sleep(0.00001)
        return result

    def write_reg(self, address: int, value: int) -> None:
        gpio = self._gpio or GPIO
        if not self._gpio_initialized or gpio is None:
            return
        gpio.output(self.pin_cs, gpio.LOW)
        self._spi_byte(address | 0x80)
        self._spi_byte(value)
        gpio.output(self.pin_cs, gpio.HIGH)

    def read_reg(self, address: int) -> int:
        gpio = self._gpio or GPIO
        if not self._gpio_initialized or gpio is None:
            return 0x00
        gpio.output(self.pin_cs, gpio.LOW)
        self._spi_byte(address & 0x7F)
        val = self._spi_byte(0x00)
        gpio.output(self.pin_cs, gpio.HIGH)
        return val

    def reset(self) -> None:
        gpio = self._gpio or GPIO
        if not self._gpio_initialized or gpio is None:
            return
        gpio.output(self.pin_rst, gpio.LOW)
        time.sleep(0.1)
        gpio.output(self.pin_rst, gpio.HIGH)
        time.sleep(0.1)

    def _set_frequency(self) -> None:
        frf = int(self.frequency_hz / 61.03515625)
        self.write_reg(self.REG_FRF_MSB, (frf >> 16) & 0xFF)
        self.write_reg(self.REG_FRF_MID, (frf >> 8) & 0xFF)
        self.write_reg(self.REG_FRF_LSB, frf & 0xFF)

    def init(self) -> bool:
        if not self._setup_gpio():
            self.is_ready = False
            return False

        self.reset()
        version = self.read_reg(self.REG_VERSION)
        if version != 0x12:
            self.logger.warning(
                "[LoRa] SX1278 transceiver not detected on 40-pin header (Read 0x%02X, expected 0x12). Running in standby.",
                version,
            )
            self.is_ready = False
            self._release_gpio()
            return False

        self.logger.info("[LoRa] SX1278 transceiver detected (Silicon Version 0x%02X).", version)

        self.write_reg(self.REG_OP_MODE, self.MODE_LONG_RANGE_MODE | self.MODE_SLEEP)
        time.sleep(0.05)
        self._set_frequency()
        self.write_reg(self.REG_OP_MODE, self.MODE_LONG_RANGE_MODE | self.MODE_STDBY)
        self.write_reg(self.REG_FIFO_TX_BASE_ADDR, 0x00)
        self.write_reg(self.REG_FIFO_RX_BASE_ADDR, 0x00)

        # PA Boost (+17 dBm) & LNA Gain
        self.write_reg(self.REG_PA_CONFIG, 0x8F)
        self.write_reg(self.REG_LNA, 0x23)

        # SF12, BW 125 kHz, CR 4/5
        self.write_reg(self.REG_MODEM_CONFIG1, 0x72)
        self.write_reg(self.REG_MODEM_CONFIG2, 0xC4)
        self.write_reg(self.REG_MODEM_CONFIG3, 0x0C)
        self.write_reg(self.REG_PREAMBLE_MSB, 0x00)
        self.write_reg(self.REG_PREAMBLE_LSB, 0x0C)
        self.write_reg(self.REG_SYNC_WORD, 0x12)
        self.write_reg(self.REG_IRQ_FLAGS, 0xFF)

        self.logger.info(
            "[LoRa] Initialized successfully on %.1f MHz (SF12 / BW125kHz).",
            self.frequency_hz / 1e6,
        )
        self.is_ready = True
        return True

    def send_message(self, message: str) -> bool:
        if not self.is_ready or not self._gpio_initialized:
            return False
        data = message.encode("ascii")
        self.write_reg(self.REG_OP_MODE, self.MODE_LONG_RANGE_MODE | self.MODE_STDBY)

        tx_base = self.read_reg(self.REG_FIFO_TX_BASE_ADDR)
        self.write_reg(self.REG_FIFO_ADDR_PTR, tx_base)

        for b in data:
            self.write_reg(self.REG_FIFO, b)

        self.write_reg(self.REG_PAYLOAD_LENGTH, len(data))
        self.write_reg(self.REG_IRQ_FLAGS, 0xFF)
        self.write_reg(self.REG_OP_MODE, self.MODE_LONG_RANGE_MODE | self.MODE_TX)

        timeout = time.time() + 10.0
        while time.time() < timeout:
            irq = self.read_reg(self.REG_IRQ_FLAGS)
            if irq & self.IRQ_TX_DONE_MASK:
                self.write_reg(self.REG_IRQ_FLAGS, self.IRQ_TX_DONE_MASK)
                self.write_reg(self.REG_OP_MODE, self.MODE_LONG_RANGE_MODE | self.MODE_STDBY)
                return True
            time.sleep(0.01)

        self.logger.warning("[LoRa] Transmission timed out after 10s!")
        return False

    def send_count(self, count: int) -> bool:
        clamped = max(0, min(int(count), 99))
        message = "%02d" % clamped
        return self.send_message(message)

    def update_count(self, count: int) -> None:
        """Updates the person count to be continuously broadcasted."""
        clamped = max(0, int(count))
        with self._count_lock:
            self.latest_count = clamped

    def increment_count(self) -> int:
        """Increments the cumulative count and returns the new total."""
        with self._count_lock:
            self.latest_count += 1
            return self.latest_count

    def _worker(self) -> None:
        next_tx_at = time.monotonic()
        last_logged_msg: Optional[str] = None
        while self._running and not self._stop_event.is_set():
            with self._count_lock:
                cnt = self.latest_count

            msg = "%02d" % max(0, min(int(cnt), 99))
            if self.is_ready:
                tx_ok = self.send_message(msg)
                if not tx_ok:
                    self.logger.warning("[LoRa] Failed to transmit person count payload '%s'", msg)
                elif msg != last_logged_msg:
                    self.logger.info("[LoRa] Broadcasting live person count: %s", msg)
                    last_logged_msg = msg
            next_tx_at = max(next_tx_at + max(0.05, float(self.interval)), time.monotonic())
            wait_sec = max(0.0, next_tx_at - time.monotonic())
            if self._stop_event.wait(wait_sec):
                break

    def start(self) -> bool:
        """Starts transmitter daemon thread."""
        self.init()  # Attempt hardware init (safe fallback if absent)
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(target=self._worker, name="LoRaTransmitter", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        """Stops transmitter thread."""
        self._running = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive() and self._thread != threading.current_thread():
            self._thread.join(timeout=3.0)

    def _release_gpio(self) -> None:
        gpio = self._gpio or GPIO
        if self._gpio_initialized and gpio is not None:
            try:
                gpio.cleanup([self.pin_sck, self.pin_mosi, self.pin_miso, self.pin_cs, self.pin_rst])
            except Exception:
                pass
            self._gpio_initialized = False
            self._gpio = None

    def cleanup(self) -> None:
        """Stops thread and releases GPIO cleanly."""
        self.stop()
        self._release_gpio()


# Global singleton instance
_lora_transmitter: Optional[LoRaPersonTransmitter] = None


def get_lora_transmitter(
    interval: float = 3.0,
    pin_sck: Optional[int] = None,
    pin_mosi: Optional[int] = None,
    pin_miso: Optional[int] = None,
    pin_cs: Optional[int] = None,
    pin_rst: Optional[int] = None,
    frequency_hz: Optional[int] = None,
    logger: Optional[logging.Logger] = None,
) -> LoRaPersonTransmitter:
    """Returns configured singleton LoRaPersonTransmitter instance."""
    global _lora_transmitter
    resolved_sck = LoRaPersonTransmitter.DEFAULT_PIN_SCK if pin_sck is None else int(pin_sck)
    resolved_mosi = LoRaPersonTransmitter.DEFAULT_PIN_MOSI if pin_mosi is None else int(pin_mosi)
    resolved_miso = LoRaPersonTransmitter.DEFAULT_PIN_MISO if pin_miso is None else int(pin_miso)
    resolved_cs = LoRaPersonTransmitter.DEFAULT_PIN_CS if pin_cs is None else int(pin_cs)
    resolved_rst = LoRaPersonTransmitter.DEFAULT_PIN_RST if pin_rst is None else int(pin_rst)
    resolved_freq = 433000000 if frequency_hz is None else int(frequency_hz)
    resolved_interval = float(interval)

    if _lora_transmitter is not None:
        explicit_override = any(
            v is not None for v in (pin_sck, pin_mosi, pin_miso, pin_cs, pin_rst, frequency_hz)
        )
        same_hw = (
            _lora_transmitter.pin_sck == resolved_sck
            and _lora_transmitter.pin_mosi == resolved_mosi
            and _lora_transmitter.pin_miso == resolved_miso
            and _lora_transmitter.pin_cs == resolved_cs
            and _lora_transmitter.pin_rst == resolved_rst
            and _lora_transmitter.frequency_hz == resolved_freq
            and float(_lora_transmitter.interval) == resolved_interval
        )
        if explicit_override and not same_hw:
            _lora_transmitter.cleanup()
            _lora_transmitter = None

    if _lora_transmitter is None:
        _lora_transmitter = LoRaPersonTransmitter(
            pin_sck=resolved_sck,
            pin_mosi=resolved_mosi,
            pin_miso=resolved_miso,
            pin_cs=resolved_cs,
            pin_rst=resolved_rst,
            frequency_hz=resolved_freq,
            interval=resolved_interval,
            logger=logger,
        )
    if logger is not None:
        _lora_transmitter.logger = logger
    return _lora_transmitter
