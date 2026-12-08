import importlib.util
import json
import os
import sys
import tempfile
import types
from unittest import mock

import gradio as gr
from PIL import Image

EXT_ROOT = os.path.dirname(os.path.abspath(__file__))
REFORGE_ROOT = os.environ.get("REFORGE_ROOT", "/run/media/pancho/MX500/cosas_linux/sd/reforge-dev")


def _load_infinity_grid():
    spec = importlib.util.spec_from_file_location("infinity_grid_port_tested", os.path.join(EXT_ROOT, "scripts", "infinity_grid.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_checks():
    from modules import processing, sd_models, sd_samplers, sd_vae, shared
    from modules_forge import bootstrap

    checks = {}
    sd_samplers.set_samplers()
    xyz_spec = importlib.util.spec_from_file_location("xyz_grid.py", os.path.join(REFORGE_ROOT, "scripts", "xyz_grid.py"))
    xyz_mod = importlib.util.module_from_spec(xyz_spec)
    xyz_spec.loader.exec_module(xyz_mod)
    from modules import scripts
    scripts.scripts_data.append(types.SimpleNamespace(script_class=types.SimpleNamespace(__module__="xyz_grid.py"), module=xyz_mod))

    ams_root = os.path.join(REFORGE_ROOT, "extensions-builtin", "reForge-advanced_model_sampling")
    sys.path.insert(0, ams_root)
    ams_spec = importlib.util.spec_from_file_location("advanced_model_sampling_script", os.path.join(ams_root, "scripts", "advanced_model_sampling_script.py"))
    ams_mod = importlib.util.module_from_spec(ams_spec)
    ams_spec.loader.exec_module(ams_mod)
    ams_mod.make_axis_on_xyz_grid()

    dt_root = os.path.join(REFORGE_ROOT, "extensions-builtin", "sd_forge_dynamic_thresholding")
    sys.path.insert(0, dt_root)
    dt_spec = importlib.util.spec_from_file_location("forge_dynamic_thresholding", os.path.join(dt_root, "scripts", "forge_dynamic_thresholding.py"))
    dt_mod = importlib.util.module_from_spec(dt_spec)
    dt_spec.loader.exec_module(dt_mod)
    if hasattr(dt_mod, "_register_xyz_axes"):
        dt_mod._register_xyz_axes()

    ig = _load_infinity_grid()
    core = ig.core

    # 1. Gradio 4.40 UI builds cleanly and callbacks return valid updates
    with gr.Blocks() as demo:
        scr = ig.Script()
        ctrls = scr.ui(False)
    checks["Gradio 4 UI builds cleanly with 9 base controls and 32 manual axis slots"] = (
        len(ctrls) == 41 and scr.title() == "Generate Infinite-Axis Grid"
    )

    # 2. Native v2.0.0 modes + dynamic xyz_grid bridge (including digits/parens in clean_mode)
    expected_modes = [
        "Schedule type",
        "Shift",
        "Variant",
        "Mu by resolution",
        "Text Encoder",
        "UNet dtype",
        "Attention kernel",
        "Refiner checkpoint",
        "Refiner switch at",
        "Refiner CFG scale",
        "Refiner sampler",
        "Refiner schedule type",
        "(AMS) SD3 Shift",
        "[DynThres] Enabled",
    ]
    missing = [m for m in expected_modes if core.clean_mode(m) not in core.valid_modes]
    checks["try_init registers native reForge image modes and dynamically imports xyz_grid axes"] = (
        len(missing) == 0
    ), f"missing={missing}"

    # 3. Validate boolean XYZ adapter passes 'True'/'False' string cleanly without leaking override_settings
    p_bool_a = types.SimpleNamespace(override_settings={"existing": 1})
    p_bool_b = types.SimpleNamespace(override_settings=dict(p_bool_a.override_settings))
    core.valid_modes[core.clean_mode("Always discard next-to-last sigma")].apply(p_bool_a, True)
    core.valid_modes[core.clean_mode("(AMS) SD3 Shift")].apply(p_bool_a, 3.25)
    checks["XYZ boolean and AMS adapters convert cleanly and isolate override_settings per cell"] = (
        p_bool_a.override_settings.get("always_discard_next_to_last_sigma") is True
        and getattr(p_bool_a, "_ams_xyz", {}).get("sd3_shift") == 3.25
        and "always_discard_next_to_last_sigma" not in p_bool_b.override_settings
    )

    # 4. End-to-end 4-axis grid execution (Steps x CFG Scale x Schedule type x Shift) with mocked process_images
    seen_calls = []

    def fake_process_images(p):
        seen_calls.append({
            "steps": p.steps,
            "cfg": p.cfg_scale,
            "scheduler": p.scheduler,
            "shift": getattr(p, "shift", None),
            "override_settings": dict(getattr(p, "override_settings", None) or {}),
        })
        img = Image.new("RGB", (64, 64), (len(seen_calls) * 40, 100, 150))
        info = f"Steps: {p.steps}, CFG scale: {p.cfg_scale}, Schedule type: {p.scheduler}, Shift: {getattr(p, 'shift', None)}"
        return processing.Processed(p, [img], seed=1234, info=info, infotexts=[info])

    with tempfile.TemporaryDirectory() as grid_dir:
        fake_sd = types.SimpleNamespace(
            sd_checkpoint_info=types.SimpleNamespace(model_name="anima-base-v1.0", title="anima-base-v1.0"),
        )
        base_p = processing.StableDiffusionProcessingTxt2Img(
            sd_model=fake_sd,
            prompt="a ceramic mug",
            negative_prompt="",
            steps=20,
            cfg_scale=7.0,
            sampler_name="Euler",
            scheduler="Automatic",
            seed=1234,
            width=512,
            height=512,
            outpath_grids=grid_dir,
        )
        manual_args = [
            "Steps", "4, 6",
            "CFG Scale", "3.5, 5.0",
            "Schedule type", "Simple",
            "Shift", "3.0",
        ] + ["", ""] * 12

        with mock.patch.object(ig, "process_images", side_effect=fake_process_images), \
             mock.patch.object(sd_models.model_data, "sd_model", fake_sd), \
             mock.patch.object(sd_models, "reload_model_weights"), \
             mock.patch.object(sd_vae, "loaded_vae_file", None), \
             mock.patch.object(ig.images, "save_image", side_effect=lambda img, path, basename="", forced_filename="", extension="png", **kw: (os.makedirs(path, exist_ok=True), img.save(os.path.join(path, f"{forced_filename}.{extension}")))):
            scr.is_img2img = False
            scr.run(
                base_p,
                True,   # do_overwrite
                True,   # generate_page
                False,  # dry_run
                True,   # validate_replace
                True,   # publish_gen_metadata
                "Create in UI",
                False,  # fast_skip
                "grid_4axis_test",
                False,  # skip_invalid
                *manual_args,
            )

        out_root = os.path.join(grid_dir, "grid_4axis_test")
        cell_pngs = sum(1 for r, _, fs in os.walk(out_root) for f in fs if f.endswith(".png") and f != "placeholder.png")
        has_html = os.path.isfile(os.path.join(out_root, "index.html"))
        has_data = os.path.isfile(os.path.join(out_root, "data.js"))
        data_txt = open(os.path.join(out_root, "data.js"), encoding="utf-8").read() if has_data else ""
        ok4 = (
            len(seen_calls) == 4
            and cell_pngs == 4
            and has_html
            and has_data
            and all(c["scheduler"] == "Simple" and c["shift"] == 3.0 for c in seen_calls)
            and '"scheduler": "Automatic"' in data_txt
        )
        checks["4-axis native grid generates all PNGs, index.html, and data.js cleanly"] = (
            ok4,
            f"calls={len(seen_calls)} cell_pngs={cell_pngs} html={has_html} data={has_data}",
        )

    return checks


def main():
    sys.path.insert(0, REFORGE_ROOT)
    with tempfile.TemporaryDirectory() as data_dir:
        sys.argv = [os.path.join(REFORGE_ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data_dir, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()

    all_ok = True
    for name, res in checks.items():
        ok, extra = res if isinstance(res, tuple) else (res, "")
        all_ok = all_ok and bool(ok)
        print("ok  " if ok else "FAIL", name, extra)
    print("OK" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
