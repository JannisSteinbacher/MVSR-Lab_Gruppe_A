#!/usr/bin/env python3
"""Generate a complete Gazebo ArUco marker model next to existing models.

Expected layout:
  project/
    tools/generate_aruco_model.py
    models/
      aruco_marker_23/

Example:
  python3 tools/generate_aruco_model.py --id 7
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=int, required=True, dest="marker_id")
    parser.add_argument("--dictionary", default="DICT_4X4_50")
    parser.add_argument("--marker-pixels", type=int, default=1000)
    parser.add_argument("--canvas-pixels", type=int, default=1200)
    parser.add_argument("--board-size", type=float, default=0.30)
    parser.add_argument("--marker-size", type=float, default=0.25)
    return parser.parse_args()


def generate_marker_image(dictionary, marker_id: int, pixels: int) -> np.ndarray:
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(
            dictionary, marker_id, pixels, borderBits=1
        )

    image = np.zeros((pixels, pixels), dtype=np.uint8)
    cv2.aruco.drawMarker(dictionary, marker_id, pixels, image, 1)
    return image


def main() -> None:
    args = parse_args()

    if not hasattr(cv2, "aruco"):
        raise RuntimeError("OpenCV wurde ohne cv2.aruco installiert.")

    if not hasattr(cv2.aruco, args.dictionary):
        raise ValueError(f"Unbekanntes ArUco-Wörterbuch: {args.dictionary}")

    if args.marker_pixels <= 0 or args.canvas_pixels <= 0:
        raise ValueError("Pixelgrößen müssen größer als 0 sein.")

    if args.canvas_pixels < args.marker_pixels:
        raise ValueError("canvas-pixels muss mindestens marker-pixels entsprechen.")

    dictionary_id = getattr(cv2.aruco, args.dictionary)
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    marker_count = int(dictionary.bytesList.shape[0])

    if not 0 <= args.marker_id < marker_count:
        raise ValueError(
            f"Marker-ID {args.marker_id} ist für {args.dictionary} ungültig. "
            f"Erlaubt: 0 bis {marker_count - 1}."
        )

    # Script liegt unter project/tools/. Der Projektordner ist daher parent.parent.
    project_dir = Path(__file__).resolve().parent.parent
    models_dir = project_dir / "models"

    model_name = f"aruco_marker_{args.marker_id}"
    model_dir = models_dir / model_name
    texture_dir = model_dir / "materials" / "textures"
    texture_path = texture_dir / f"aruco_{args.marker_id}.png"

    texture_dir.mkdir(parents=True, exist_ok=True)

    marker = generate_marker_image(
        dictionary, args.marker_id, args.marker_pixels
    )

    canvas = np.full(
        (args.canvas_pixels, args.canvas_pixels), 255, dtype=np.uint8
    )
    margin = (args.canvas_pixels - args.marker_pixels) // 2
    canvas[
        margin : margin + args.marker_pixels,
        margin : margin + args.marker_pixels,
    ] = marker

    if not cv2.imwrite(str(texture_path), canvas):
        raise RuntimeError(f"PNG konnte nicht geschrieben werden: {texture_path}")

    model_config = f'''<?xml version="1.0"?>
<model>
  <name>ArUco marker {args.marker_id}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author>
    <name>Generated locally</name>
  </author>
  <description>{args.dictionary}, marker ID {args.marker_id}. Board {args.board_size:.3f} m, marker {args.marker_size:.3f} m.</description>
</model>
'''

    model_sdf = f'''<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{model_name}">
    <static>true</static>
    <link name="marker_link">
      <visual name="marker_visual">
        <cast_shadows>false</cast_shadows>
        <geometry>
          <plane>
            <normal>0 0 1</normal>
            <size>{args.board_size:.6f} {args.board_size:.6f}</size>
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
    </link>
  </model>
</sdf>
'''

    (model_dir / "model.config").write_text(model_config, encoding="utf-8")
    (model_dir / "model.sdf").write_text(model_sdf, encoding="utf-8")

    print(f"Gazebo-Modell erstellt: {model_dir}")
    print(f"Textur: {texture_path}")
    print("World-Eintrag:")
    print(
        f'''<include>\n'''
        f'''  <name>{model_name}_wall</name>\n'''
        f'''  <uri>model://{model_name}</uri>\n'''
        f'''  <pose>0 0 1.4 0 -1.5708 0</pose>\n'''
        f'''</include>'''
    )


if __name__ == "__main__":
    main()
