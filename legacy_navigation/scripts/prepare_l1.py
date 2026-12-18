"""Expand the vendor's dual-arm L1 XACRO without installing a ROS workspace.

Requires xacro and PyYAML. The SDK itself is kept unchanged.
"""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import xacro
import xacro.substitution_args


ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION = ROOT / 'assets/l1_air/l1_air_sdk_v1.2.0/publish/modules/src/xarm_description'
OUTPUT = ROOT / 'generated/l1_air'


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def resolve_package(name):
        if name != 'xarm_description':
            raise ValueError(f'Unexpected ROS package: {name}')
        return str(DESCRIPTION)

    xacro.substitution_args._eval_find = resolve_package
    doc = xacro.process_file(
        str(DESCRIPTION / 'urdf/robot/v10.urdf.xacro'),
        mappings={'bimanual': 'true', 'hand': 'true', 'ros2_control': 'false'},
    )
    robot = ET.fromstring(doc.toxml())
    robot.set('name', 'l1_air')
    # The SDK anchors the body to a dummy world link for RViz. A mobile asset
    # needs its body as the root; leave arm/gripper joints intact.
    for joint in list(robot.findall('joint')):
        parent = joint.find('parent')
        if parent is not None and parent.get('link') == 'world':
            if joint.get('type') != 'fixed':
                raise ValueError('Unexpected non-fixed world joint')
            robot.remove(joint)
    for link in list(robot.findall('link')):
        if link.get('name') == 'world':
            robot.remove(link)
    for mesh in robot.iter('mesh'):
        original = mesh.get('filename', '')
        prefix = 'package://xarm_description/'
        if original.startswith(prefix):
            path = DESCRIPTION / original[len(prefix):]
            if not path.is_file():
                raise FileNotFoundError(path)
            mesh.set('filename', str(path))
    links = {p.get('name') for p in robot.findall('link')}
    children = set()
    for joint in robot.findall('joint'):
        parent = joint.find('parent').get('link')
        child = joint.find('child').get('link')
        if parent not in links or child not in links:
            raise ValueError(f'Invalid joint: {joint.get("name")}')
        children.add(child)
    roots = links - children
    if len(roots) != 1:
        raise ValueError(f'Expected a single robot root, got {roots}')
    ET.indent(robot, space='  ')
    output = OUTPUT / 'l1_air.urdf'
    ET.ElementTree(robot).write(output, encoding='utf-8', xml_declaration=True)
    report = {
        'source': str(DESCRIPTION), 'urdf': str(output), 'root_link': roots.pop(),
        'links': len(links),
        'joints': [{'name': j.get('name'), 'type': j.get('type')} for j in robot.findall('joint')],
        'wheel_joints': [j.get('name') for j in robot.findall('joint')
                         if 'wheel' in j.get('name', '').lower()],
        'notes': 'Dual-arm SDK geometry; no independently articulated wheel model is provided.',
    }
    (OUTPUT / 'source_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
