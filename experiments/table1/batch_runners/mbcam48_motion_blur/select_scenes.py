"""[Table 1 right, MBcam48 batch] Lock 60 captured scenes and three previously reviewed cameras per scene."""
import os
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
PROJECT = RESULTS.parent
RUNS = Path(os.environ.get('SCPS_RUNS', '/mnt/d/CG-Experiments/runs'))
EXTENSION = RESULTS / 'dof16/extension_experiment'
OLD_PROTOCOL = RESULTS / 'dof16/next_cohort_protocol'
ORIGINAL_CAMERAS = RUNS / '04_thin_lens_references_20_scenes_2026-12-10'
GPU_CAMERAS = RUNS / '11_gpu_ablation_five_scenes_2026-12-10'

FIVE = """
truck train garden stump bonsai room counter drjohnson playroom auditorium courthouse lighthouse
caterpillar_construction_site church palace woodland_curve pedestrian_shopping_plaza glass_skybridge
open_park_drive blue_highrise_lounge plant_lined_office_hall fenced_sports_court
historic_main_street industrial_pipework colorful_exhibition_hall red_pump_room geometric_mural
riverside_boardwalk lecture_theater corner_market
""".split()
THREE = """
flowers treehill barn temple m60_outdoor_display forest_pavilion_plaza mountain_lodge_lawn
red_brick_campus_walk wooded_campus_courtyard shuttered_shop_stairway highrise_indoor_garden
orange_door_lounge blue_library_reading_room cafe_poster_alcove suburban_intersection white_highrise_kitchen
covered_glass_walkway school_bus_lane carpeted_gallery circular_sofa_lobby
suburban_house barrier_lined_avenue loading_dock kiosk_counter outdoor_campus_terrace
fenced_service_alley timber_footbridge red_flower_border elevated_road_crossing open_meadow
""".split()


def read(path):
    return json.loads(path.read_bytes())


def plan():
    cohorts = {}
    for file in (OLD_PROTOCOL / 'cohort_plan.json', OLD_PROTOCOL / 'remaining_cohort_plan.json',
                 EXTENSION / 'cases.json'):
        cohorts.update({c['name']: c for c in read(file) if c['kind'] == 'real_scenes'})
    collected = []
    assert len(FIVE) == len(THREE) == 30 and len(set(FIVE + THREE)) == 60
    for group, names in (('five', FIVE), ('three', THREE)):
        for name in names:
            case = cohorts.get(name)
            model = PROJECT / 'data/models' / ('real_scenes/' + name if case else name)
            if case:
                ids = [view['camera_index'] for view in case['views']]
                camera = Path(case['camera_path']) if case.get('camera_path') else model / 'cameras.json'
            else:
                for source in (ORIGINAL_CAMERAS / name / 'jobs_dof16.json', GPU_CAMERAS / name / 'views_dof16.json'):
                    if source.is_file():
                        ids = [view['camera_index'] for view in read(source)['jobs']]
                        break
                else:
                    raise FileNotFoundError(f'Missing prior camera selection for {name}')
                camera = model / 'cameras.json'
            if not camera.is_file():
                raise FileNotFoundError(camera)
            point = model / 'point_cloud/iteration_30000/point_cloud.ply'
            assert point.is_file() and len(set(ids)) == len(ids) == 3
            assert max(ids) < len(read(camera))
            collected.append(dict(name=name, group=group, model=str(model), cameras=str(camera),
                                  camera_indices=ids))
    out = HERE / 'cases.json'
    contents = json.dumps(collected, indent=2)+'\n'
    if out.is_file() and out.read_text() != contents:
        raise RuntimeError(f'Refusing to replace the frozen camera plan at {out}')
    out.write_text(contents)
    print(f'{len(collected)} real scenes and {sum(len(c["camera_indices"]) for c in collected)} selected views.')


if __name__ == '__main__':
    plan()

