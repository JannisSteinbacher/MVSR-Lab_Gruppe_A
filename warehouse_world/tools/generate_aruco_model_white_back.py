#!/usr/bin/env python3
'''Generate a Gazebo ArUco model with a textured front and a white back.

Expected project layout:
  project/
    tools/
      generate_aruco_model.py
    models/

Examples:
  python3 tools/generate_aruco_model.py --id 8 0.3 0.3
  python3 tools/generate_aruco_model.py --id 14 2 2.3
  python3 tools/generate_aruco_model.py --id 7

The optional values after --id are the board width and height in metres.
If no dimensions are supplied, 0.30 m x 0.30 m is used.
If only one dimension is supplied, a square board is generated.

The ArUco code itself always remains square. On rectangular boards it is
centred on a white rectangular background so that it is not distorted.
'''

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


DEFAULT_BOARD_SIZE = 0.30
DEFAULT_MARKER_RATIO = 1000.0 / 1200.0
PLANE_OFFSET = 0.0005


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Erzeugt ein Gazebo-ArUco-Modell mit Marker-Vorderseite "
            "und weißer Rückseite."
        ),
        epilog=(
            "Beispiele:\n"
            "  %(prog)s --id 8 0.3 0.3\n"
            "  %(prog)s --id 14 2 2.3\n"
            "  %(prog)s --id 7\n"
            "  %(prog)s --id 14 2 2.3 --marker-size 1.5"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--id",
        type=int,
        required=True,
        dest="marker_id",
        help="ArUco-Marker-ID.",
    )
    parser.add_argument(
        "width",
        type=float,
        nargs="?",
        default=None,
        help="Breite des Schildes in Metern; Standard: 0.30.",
    )
    parser.add_argument(
        "height",
        type=float,
        nargs="?",
        default=None,
        help="Höhe des Schildes in Metern; Standard: wie Breite.",
    )
    parser.add_argument(
        "--dictionary",
        default="DICT_4X4_50",
        help="OpenCV-ArUco-Wörterbuch; Standard: DICT_4X4_50.",
    )
    parser.add_argument(
        "--canvas-pixels",
        type=int,
        default=1200,
        help=(
            "Pixelzahl der längeren Texturkante; Standard: 1200. "
            "Die andere Kante wird aus dem Seitenverhältnis berechnet."
        ),
    )
    parser.add_argument(
        "--marker-size",
        type=float,
        default=None,
        help=(
            "Optionale physische Kantenlänge des quadratischen ArUco-Codes "
            "in Metern. Ohne Angabe belegt der Code etwa 83,33 Prozent "
            "der kürzeren Schildkante."
        ),
    )
    parser.add_argument(
        "--board-size",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )

    return parser.parse_args()


def resolve_board_size(args: argparse.Namespace) -> Tuple[float, float]:
    '''Resolve width and height and retain compatibility with --board-size.'''
    if args.board_size is not None:
        if args.width is not None or args.height is not None:
            raise ValueError(
                "--board-size darf nicht zusammen mit Breite oder Höhe "
                "verwendet werden."
            )
        width = args.board_size
        height = args.board_size
    elif args.width is None:
        width = DEFAULT_BOARD_SIZE
        height = DEFAULT_BOARD_SIZE
    elif args.height is None:
        width = args.width
        height = args.width
    else:
        width = args.width
        height = args.height

    if width <= 0.0 or height <= 0.0:
        raise ValueError("Breite und Höhe müssen größer als 0 sein.")

    return float(width), float(height)


def calculate_texture_size(
    board_width: float,
    board_height: float,
    longest_edge_pixels: int,
) -> Tuple[int, int, float]:
    '''Return texture width, height and pixels per metre.'''
    if longest_edge_pixels <= 0:
        raise ValueError("canvas-pixels muss größer als 0 sein.")

    longest_edge = max(board_width, board_height)
    pixels_per_metre = longest_edge_pixels / longest_edge

    texture_width = max(1, round(board_width * pixels_per_metre))
    texture_height = max(1, round(board_height * pixels_per_metre))

    return texture_width, texture_height, pixels_per_metre


def resolve_marker_geometry(
    board_width: float,
    board_height: float,
    marker_size: float | None,
    pixels_per_metre: float,
) -> Tuple[float, int]:
    '''Return physical and pixel size of the undistorted square marker.'''
    shortest_edge = min(board_width, board_height)

    if marker_size is None:
        marker_size = shortest_edge * DEFAULT_MARKER_RATIO

    if marker_size <= 0.0:
        raise ValueError("marker-size muss größer als 0 sein.")

    if marker_size > shortest_edge:
        raise ValueError(
            "marker-size darf nicht größer als die kürzere Schildkante sein."
        )

    marker_pixels = max(1, round(marker_size * pixels_per_metre))
    return float(marker_size), marker_pixels


def generate_marker_image(
    dictionary,
    marker_id: int,
    pixels: int,
) -> np.ndarray:
    '''Generate one square ArUco image.'''
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(
            dictionary,
            marker_id,
            pixels,
            borderBits=1,
        )

    image = np.zeros((pixels, pixels), dtype=np.uint8)
    cv2.aruco.drawMarker(
        dictionary,
        marker_id,
        pixels,
        image,
        1,
    )
    return image


def main() -> None:
    args = parse_args()
    board_width, board_height = resolve_board_size(args)

    if not hasattr(cv2, "aruco"):
        raise RuntimeError("OpenCV wurde ohne cv2.aruco installiert.")

    if not hasattr(cv2.aruco, args.dictionary):
        raise ValueError(
            f"Unbekanntes ArUco-Wörterbuch: {args.dictionary}"
        )

    dictionary_id = getattr(cv2.aruco, args.dictionary)
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    marker_count = int(dictionary.bytesList.shape[0])

    if not 0 <= args.marker_id < marker_count:
        raise ValueError(
            f"Marker-ID {args.marker_id} ist für {args.dictionary} ungültig. "
            f"Erlaubt: 0 bis {marker_count - 1}."
        )

    (
        texture_width,
        texture_height,
        pixels_per_metre,
    ) = calculate_texture_size(
        board_width,
        board_height,
        args.canvas_pixels,
    )

    marker_size, marker_pixels = resolve_marker_geometry(
        board_width,
        board_height,
        args.marker_size,
        pixels_per_metre,
    )

    project_dir = Path(__file__).resolve().parent.parent
    models_dir = project_dir / "models"

    model_name = f"aruco_marker_{args.marker_id}"
    model_dir = models_dir / model_name
    texture_dir = model_dir / "materials" / "textures"
    texture_path = texture_dir / f"aruco_{args.marker_id}.png"

    texture_dir.mkdir(parents=True, exist_ok=True)

    marker = generate_marker_image(
        dictionary,
        args.marker_id,
        marker_pixels,
    )

    canvas = np.full(
        (texture_height, texture_width),
        255,
        dtype=np.uint8,
    )

    margin_x = (texture_width - marker_pixels) // 2
    margin_y = (texture_height - marker_pixels) // 2

    canvas[
        margin_y : margin_y + marker_pixels,
        margin_x : margin_x + marker_pixels,
    ] = marker

    if not cv2.imwrite(str(texture_path), canvas):
        raise RuntimeError(
            f"PNG konnte nicht geschrieben werden: {texture_path}"
        )

    model_config = f'''<?xml version="1.0"?>
<model>
  <name>ArUco marker {args.marker_id}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author>
    <name>Generated locally</name>
  </author>
  <description>
    {args.dictionary}, marker ID {args.marker_id}.
    Board {board_width:.3f} m x {board_height:.3f} m.
    Marker {marker_size:.3f} m x {marker_size:.3f} m.
    Textured front and white back.
  </description>
</model>
'''

    model_sdf = f'''<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{model_name}">
    <static>true</static>

    <link name="marker_link">
      <!-- Textured front, visible from local +Z. -->
      <visual name="marker_front">
        <pose>0 0 {PLANE_OFFSET:.6f} 0 0 0</pose>
        <cast_shadows>false</cast_shadows>

        <geometry>
          <plane>
            <normal>0 0 1</normal>
            <size>{board_width:.6f} {board_height:.6f}</size>
          </plane>
        </geometry>

        <material>
          <ambient>1 1 1 1</ambient>
          <diffuse>1 1 1 1</diffuse>
          <specular>0 0 0 1</specular>

          <pbr>
            <metal>
              <albedo_map>model://{model_name}/materials/textures/aruco_{args.marker_id}.png</albedo_map>
              <metalness>0.0</metalness>
              <roughness>1.0</roughness>
            </metal>
          </pbr>
        </material>
      </visual>

      <!-- Plain white back, visible from local -Z. -->
      <visual name="marker_back">
        <pose>0 0 {-PLANE_OFFSET:.6f} 3.14159265359 0 0</pose>
        <cast_shadows>false</cast_shadows>

        <geometry>
          <plane>
            <normal>0 0 1</normal>
            <size>{board_width:.6f} {board_height:.6f}</size>
          </plane>
        </geometry>

        <material>
          <ambient>1 1 1 1</ambient>
          <diffuse>1 1 1 1</diffuse>
          <specular>0 0 0 1</specular>
        </material>
      </visual>
    </link>
  </model>
</sdf>
'''

    config_path = model_dir / "model.config"
    sdf_path = model_dir / "model.sdf"

    config_path.write_text(model_config, encoding="utf-8")
    sdf_path.write_text(model_sdf, encoding="utf-8")

    print(f"Gazebo-Modell erstellt: {model_dir}")
    print(f"Textur: {texture_path}")
    print(f"Schild: {board_width:.3f} m x {board_height:.3f} m")
    print(f"ArUco-Code: {marker_size:.3f} m x {marker_size:.3f} m")
    print(f"Textur: {texture_width} px x {texture_height} px")
    print("Vorderseite: ArUco-Textur")
    print("Rückseite: weiß")
    print("World-Eintrag:")
    print(
        f"<include>\n"
        f"  <name>{model_name}_wall</name>\n"
        f"  <uri>model://{model_name}</uri>\n"
        f"  <pose>0 0 1.4 0 -1.5708 0</pose>\n"
        f"</include>"
    )


if __name__ == "__main__":
    main()
