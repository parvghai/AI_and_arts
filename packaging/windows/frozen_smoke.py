"""Opt-in release validation using real bundled models and the actual Tk app.

Run with VinylStudio.exe --self-test ABSOLUTE_REPORT_PATH. Test data is isolated
beside the report. Network sockets are denied inside this process. This does not
claim to reproduce a clean OS, physical disconnection, or multiple monitor DPIs.
"""
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback


def run(report_path):
    report_path = Path(report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    scratch = report_path.parent / (report_path.stem + '-data')
    scratch.mkdir(exist_ok=True)
    os.environ['LOCALAPPDATA'] = str(scratch)
    import socket
    def deny(*args, **kwargs):
        raise RuntimeError('Network denied by release self-test')
    socket.socket.connect = deny
    socket.socket.connect_ex = deny
    socket.create_connection = deny
    report = {'frozen': bool(getattr(sys, 'frozen', False)), 'checks': [],
              'network': 'socket connections denied within test process',
              'unverified': ['clean Windows without Python installed', 'physical network disconnection',
                             'other physical display DPI settings', 'audible output quality']}
    app = None
    errors = []
    def save():
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    save()
    try:
        import torch
        import mido
        import tkinter as tk
        import ctypes
        from unittest.mock import patch
        from config import APP_DIR, LOG_DIR, model_checkpoint
        from vinyl_gui import VinylStudio
        from ml.lora import load_base, attach_lora, save_adapter
        from composition import validate_timeline
        report['torch'] = torch.__version__
        assert torch.version.cuda is None, 'Release must use CPU-only PyTorch'
        app = VinylStudio()
        app.root.report_callback_exception = lambda *exc: errors.append(''.join(traceback.format_exception(*exc)))
        report['display'] = {'screen': [app.root.winfo_screenwidth(), app.root.winfo_screenheight()],
                             'tk': app.root.tk.call('info', 'patchlevel')}
        if os.name == 'nt':
            user32 = ctypes.windll.user32
            user32.GetThreadDpiAwarenessContext.restype = ctypes.c_void_p
            user32.GetAwarenessFromDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            context = user32.GetThreadDpiAwarenessContext()
            report['display']['awareness'] = user32.GetAwarenessFromDpiAwarenessContext(context)
            report['display']['dpi'] = user32.GetDpiForWindow(app.root.winfo_id())
            assert report['display']['awareness'] == 2, 'Expected per-monitor awareness'
        def ui(fn):
            done = threading.Event()
            result = []
            def execute():
                try: result.append((True, fn()))
                except BaseException as exc: result.append((False, exc))
                finally: done.set()
            app.root.after(0, execute)
            if not done.wait(40): raise TimeoutError('Tk callback timed out')
            ok, value = result[0]
            if not ok: raise value
            return value
        def record(name):
            if errors: raise AssertionError(errors)
            report['checks'].append(name)
            save()
        def generated(count):
            deadline = time.monotonic() + 60
            while app._generating and time.monotonic() < deadline:
                time.sleep(.05)
            assert not app._generating, 'Generation timed out'
            assert len(app.composition.interactions) == count
            assert app.composition.interactions[-1].metadata['model'].startswith('LSTM'), 'Fallback is not a pass'
            assert validate_timeline(app.composition.events, monophonic_sources=('ai',))['valid']
        def work():
            try:
                assert app.ml_generator.loaded, app.ml_generator.load_error
                assert not ui(app.lora.enabled.get)
                if report['frozen']:
                    assert not LOG_DIR.is_relative_to(APP_DIR)
                record('startup, CPU model load, LoRA off, writable-data separation')
                ui(lambda: (app.bpm.set(120), app.temperature.set(.65), app.duration.set('2 seconds')))
                ui(lambda: app._choose_note('C'))
                generated(1)
                record('note selection and real baseline AI generation; tempo/duration/temperature')
                ui(app._play)
                time.sleep(.15)
                assert app.player.is_playing
                ui(app._pause)
                assert app.player.is_paused
                ui(app._pause)
                assert not app.player.is_paused
                ui(lambda: (app.progress.set(300), app._seek()))
                time.sleep(.1)
                ui(app._stop)
                report['playback_backend'] = app.player.playback_mode
                record('playback scheduling, pause/resume, seek, stop')
                ui(app._regenerate)
                generated(1)
                ui(lambda: app._choose_note('D'))
                generated(2)
                ui(app._undo)
                assert len(app.composition.interactions) == 1
                record('regenerate and undo')
                midi = scratch / 'composition.mid'
                session = scratch / 'composition.json'
                with patch('tkinter.filedialog.asksaveasfilename', return_value=str(midi)):
                    ui(app._export_midi)
                assert any(msg.type == 'note_on' for track in mido.MidiFile(midi).tracks for msg in track)
                with patch('tkinter.filedialog.asksaveasfilename', return_value=str(session)):
                    ui(app._export_log)
                assert json.loads(session.read_text())['events']
                ui(app._clear)
                with patch('tkinter.filedialog.askopenfilename', return_value=str(session)):
                    ui(app._restore)
                assert len(app.composition.interactions) == 1
                ui(app._save_log)
                assert app._autosave_path.exists()
                ui(app._save_preferences)
                assert app._preferences_path.exists()
                record('MIDI export/reparse, JSON export, restore, autosave, preferences')
                ui(lambda: app.model_choice.set('LSTM 4x768 (experimental)'))
                ui(app._select_model)
                assert app.ml_generator.loaded, app.ml_generator.load_error
                ui(lambda: app._choose_note('E'))
                generated(2)
                record('switch model and real 4x768 AI generation')
                base = model_checkpoint('best_model_4x768.pt')
                model, _ = load_base(base)
                attach_lora(model, rank=1, alpha=1.)
                adapter = scratch / ('zero-adapter-' + str(time.time_ns()) + '.pt')
                save_adapter(adapter, model, base, 1, 1.)
                del model
                ui(lambda: app.lora.enabled.set(True))
                ui(app.lora.changed)
                with patch('tkinter.filedialog.askopenfilename', return_value=str(adapter)):
                    ui(app.lora.browse)
                ui(app.lora.apply)
                assert ui(lambda: app.lora.ready), app.ml_generator.load_error
                ui(lambda: app._choose_note('G'))
                generated(3)
                ui(app.lora.disable)
                record('GUI LoRA browse/apply, zero adapter inference, disable; no training')
                report['window_sizes'] = []
                for width, height in ((1280,668),(1366,768),(1920,1080),(1920,1200),(2560,1440),(2560,1600),(3840,2160)):
                    ui(lambda w=width,h=height: app.root.geometry(f'{w}x{h}+0+0'))
                    time.sleep(.2)
                    ui(app.layout.fit)
                    actual = ui(lambda: [app.root.winfo_width(), app.root.winfo_height()])
                    ui(lambda: app._switch_view('Circular'))
                    def check_circle():
                        circles = [app.visual.coords(i) for i in app.visual.find_all() if app.visual.type(i) == 'oval']
                        assert circles, 'Missing vinyl'
                        assert all(abs((b[2]-b[0])-(b[3]-b[1])) < 1 for b in circles)
                        assert app.progress.winfo_ismapped()
                        assert app.progress.winfo_rootx() >= app.root.winfo_rootx()
                        assert app.progress.winfo_rooty()+app.progress.winfo_height() <= app.root.winfo_rooty()+app.root.winfo_height()
                    ui(check_circle)
                    ui(lambda: app._switch_view('Timeline'))
                    report['window_sizes'].append({'requested': [width,height], 'actual': actual})
                ui(lambda: app.root.state('zoomed'))
                time.sleep(.2)
                ui(lambda: app.root.state('normal'))
                record('actual window resize/maximize/restore, circular vinyl geometry, timeline, transport bounds')
                report['status'] = 'passed'
            except BaseException:
                report['status'] = 'failed'
                report['error'] = traceback.format_exc()
            finally:
                report['tk_errors'] = errors
                save()
                ui(app._on_close)
        worker = threading.Thread(target=work, daemon=True)
        app.root.after(100, worker.start)
        app.run()
        worker.join(timeout=3)
        report['checks'].append('clean Tk mainloop shutdown')
    except BaseException:
        report['status'] = 'failed'
        report['error'] = traceback.format_exc()
        if app and not app._closed:
            app._on_close()
    save()
    return 0 if report.get('status') == 'passed' else 1
