"""[Tables 1-3, balanced extension cohort] Choose and freeze the balanced extension cohort."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from extension import HERE, MODELS, cohort, import_historical

REAL = """
industrial_pipework brick_courtyard_steps riverside_boardwalk traffic_light_crossing
fenced_service_alley orange_door_lounge lime_elevator_bank barrier_lined_avenue
carpeted_gallery wood_cabinet_room corner_market dark_cinema_corridor kiosk_counter
timber_footbridge lecture_theater circular_sofa_lobby suburban_house white_stoop_rowhouses
loading_dock open_meadow elevated_road_crossing covered_glass_walkway historic_main_street
school_bus_lane geometric_mural metal_arch_installation red_flower_border spiral_stair_garden
red_pump_room colorful_exhibition_hall
""".split()
OBJECTS = """
amber_fibula octave_virginal antonius_violin guitar spinet_organ_clock ceramic_horn
lidded_neck_amphora glass_perfume_bottle covered_sugar_bowl bird_rim_beaker wine_jug
xantil_deity_censer eye_idol standard_finial philosopher_lamp_stand dress_ornament
carved_pomegranate queen_canopic_jar marble_market_woman reclining_figure
rooster ceramic_llama resting_bovine long_snouted_animal ibex lion_figure
column_base prayer_desk sutra_chest saint_george_and_dragon
""".split()


def make_case(group, name, index):
    folder = MODELS / group / name
    cameras = cohort.load_cameras_json(str(folder / 'cameras.json'))
    point = folder / 'point_cloud/iteration_30000/point_cloud.ply'
    scene = cohort.load_3dgs_ply(str(point))
    backend = cohort.GsplatBackend(scene)
    real = group == 'real_scenes'
    background = [0, 0, 0] if real else [1, 1, 1]
    if real:
        from prepare_cohort_references import choose_views
        api = SimpleNamespace(gps_camera=cohort.gps_camera, visible_depths=cohort.visible_depths,
                              weighted_quantile=cohort.weighted_quantile)
        picks = choose_views(cameras, scene, backend, background, api)
    else:
        picks = []
        for cam_index, entry in enumerate(cameras):
            cam = cohort.gps_camera(entry, 320, size_from=cameras[0])
            preview = backend.render([(cam.w2c, cam.K)], cam.width, cam.height, background)[0]
            gray = preview.mean(axis=2)
            foreground = np.min(preview, axis=2) < 0.90
            score = float(foreground.mean() + np.mean(abs(np.diff(gray, axis=1))))
            picks.append(dict(index=cam_index, preview=preview, score=score))
        picks = [max(picks, key=lambda p: p['score'])]
    views = []
    for pick in picks:
        preview = pick['preview']
        h, w = preview.shape[:2]
        if real:
            anchor = [0.5, 0.5]
        else:
            yy, xx = np.where(preview.min(axis=2) < 0.90)
            assert len(xx) > h * w * 0.01
            anchor = [float(np.median(xx)/w), float(np.median(yy)/h)]
        views.append(dict(camera_index=pick['index'], anchor_uv=anchor))
    case = dict(kind=group, name=name, display_name=name.replace('_', ' '),
                method_count=5, views=views, background=background)
    if not real:
        case.update(group=9+index//7,
                    crop_fraction=[max(0, anchor[0]-.19), max(0, anchor[1]-.19),
                                   min(1, anchor[0]+.19), min(1, anchor[1]+.19)])
    return case


def plan():
    manifest = HERE / 'cases.json'
    if manifest.exists():
        return cohort.read(manifest)
    source = cohort.PROJECT / 'data/cohort_extension'
    result = []
    for group, names in (('real_scenes', REAL), ('objects', OBJECTS)):
        approved = {row['name'] for row in cohort.read(source / f'{group}_added.json')}
        assert len(names) == len(set(names)) == 30 and set(names) <= approved
        for index, name in enumerate(names):
            cache = HERE / 'camera_selection' / f'{name}.json'
            cache.parent.mkdir(exist_ok=True)
            if not cache.is_file():
                cohort.save(cache, make_case(group, name, index))
                torch.cuda.empty_cache()
            case = cohort.read(cache)
            result.append(case)
            print(f'Selected {group}/{name}: {[v["camera_index"] for v in case["views"]]}', flush=True)
    cohort.save(manifest, result, freeze=True)
    return result

