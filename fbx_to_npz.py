#!/usr/bin/env python3
"""
FBX Batch Processor - Point Cloud Version
Automatically extracts joint positions and exports normalized point clouds from FBX files.
Supports both standard and Mixamo joint naming conventions, with namespace-safe detection.

Requirements:
    pip install FbxPython numpy

Usage:
    python fbx_processor.py input_folder output_folder
"""

import os
from os.path import exists
import sys
import json
import argparse
import numpy as np
from pathlib import Path

try:
    import fbx
except ImportError:
    print("FbxPython not found. Install with: pip install FbxPython")
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    print("NumPy not found. Install with: pip install numpy")
    sys.exit(1)

INPUT_DIR = r"C:\Users\ryanw\OneDrive\05_work\02_autoRig\data\sourceData"      # folder containing your FBX files

OUTPUT_DIRS = {
    0: r"C:\Users\ryanw\OneDrive\05_work\02_autoRig\data\train",  # train directory (0)
    1: r"C:\Users\ryanw\OneDrive\05_work\02_autoRig\data\test"    # test directory (1)
}

# CHANGE THIS TO SWITCH OUTPUT DIRECTORIES: 0 = train, 1 = test
OUTPUT_DIR_CHOICE = 1

# Point cloud settings
NUM_POINTS = 2048  # Number of points to sample from mesh
NORMALIZE_SCALE = True  # Whether to normalize point cloud to unit sphere
CENTER_ORIGIN = True  # Whether to center point cloud at origin

NORMALIZED_DATA_OUTPUT = {
    "scale": None,
    "offset": None
}

# Define your standard joint hierarchy
JOINT_ORDER = [
    "root", "spine1", "spine2", "chest", "neck", "head",
    "clavicle_L", "shoulder_L", "elbow_L", "wrist_L",
    "clavicle_R", "shoulder_R", "elbow_R", "wrist_R",
    "hip_L", "knee_L", "ankle_L", "ball_L",
    "hip_R", "knee_R", "ankle_R", "ball_R",
]

# Mixamo to standard joint name mapping
MIXAMO_JOINT_MAPPING = {
    # Core spine
    "Hips": "root",
    "Spine": "spine1", 
    "Spine1": "spine2",
    "Spine2": "chest",
    "Neck": "neck",
    "Head": "head",
    
    # Left arm
    "LeftShoulder": "clavicle_L",
    "LeftArm": "shoulder_L", 
    "LeftForeArm": "elbow_L",
    "LeftHand": "wrist_L",
    
    # Right arm  
    "RightShoulder": "clavicle_R",
    "RightArm": "shoulder_R",
    "RightForeArm": "elbow_R", 
    "RightHand": "wrist_R",
    
    # Left leg
    "LeftUpLeg": "hip_L",
    "LeftLeg": "knee_L",
    "LeftFoot": "ankle_L",
    "LeftToeBase": "ball_L",
    
    # Right leg
    "RightUpLeg": "hip_R", 
    "RightLeg": "knee_R",
    "RightFoot": "ankle_R",
    "RightToeBase": "ball_R",
}

# Create reverse mapping for lookup
STANDARD_TO_MIXAMO = {v: k for k, v in MIXAMO_JOINT_MAPPING.items()}

class FBXProcessor:
    def __init__(self):
        self.manager = fbx.FbxManager.Create()
        self.importer = fbx.FbxImporter.Create(self.manager, "")
        self.is_mixamo = False

    def __del__(self):
        if hasattr(self, 'manager') and self.manager:
            self.manager.Destroy()

    # ------------------ Name normalization ------------------
    def is_skeleton_node(self, node):
        """Safely check if a node is a skeleton node, handling different FBX SDK versions."""
        attr = node.GetNodeAttribute()
        if not attr:
            return False
        
        # Try different FBX SDK enum formats
        try:
            # Try the standard format first
            return attr.GetAttributeType() == fbx.FbxNodeAttribute.eSkeleton
        except AttributeError:
            try:
                # Try the EType format
                return attr.GetAttributeType() == fbx.FbxNodeAttribute.EType.eSkeleton
            except AttributeError:
                try:
                    # Try the numeric value (eSkeleton is typically 4)
                    return attr.GetAttributeType() == 4
                except:
                    return False

    def _base_name(self, s: str) -> str:
        """Strip namespaces, paths, and numeric suffixes from a name."""
        if not s:
            return s
        s = s.split(':')[-1]   # remove namespaces (mixamorig:Hips → Hips)
        s = s.split('|')[-1]   # remove paths (Armature|Hips → Hips)
        if '.' in s and s.rsplit('.', 1)[-1].isdigit():  # remove Blender suffix
            s = s.rsplit('.', 1)[0]
        return s

    # ------------------ FBX loading ------------------
    def load_fbx(self, fbx_path):
        """Load an FBX file into a fresh scene."""
        self.scene = fbx.FbxScene.Create(self.manager, "")  # recreate scene each time
        if not self.importer.Initialize(str(fbx_path)):
            print(f"Failed to initialize importer for {fbx_path}")
            return False
        if not self.importer.Import(self.scene):
            print(f"Failed to import {fbx_path}")
            return False
        self.detect_naming_convention()
        return True

    # ------------------ Naming convention detection ------------------
    def _iter_skeleton_basenames(self):
        """Return a set of all skeleton joint names (normalized, lowercase)."""
        names = set()
        def walk(node):
            if self.is_skeleton_node(node):
                names.add(self._base_name(node.GetName()).lower())
            for i in range(node.GetChildCount()):
                walk(node.GetChild(i))
        walk(self.scene.GetRootNode())
        return names

    def detect_naming_convention(self):
        mixamo_indicators = ["Hips", "LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg"]
        standard_indicators = ["root", "spine1", "clavicle_L", "hip_L"]

        names = self._iter_skeleton_basenames()

        mixamo_found = sum(1 for s in mixamo_indicators if s.lower() in names)
        standard_found = sum(1 for s in standard_indicators if s.lower() in names)

        self.is_mixamo = mixamo_found > standard_found
        naming_type = "Mixamo" if self.is_mixamo else "Standard"
        print(f"Detected naming convention: {naming_type}")

        # Debug examples
        indicators = mixamo_indicators if self.is_mixamo else standard_indicators
        print("Sample joints found:")
        for ind in indicators[:3]:
            j = self.find_joint_by_name(ind)
            if j:
                print(f"  - {j.GetName()}")

    # ------------------ Joint search ------------------
    def find_joint_by_exact_name(self, name, node=None):
        if node is None:
            node = self.scene.GetRootNode()
        target = self._base_name(name)
        if self.is_skeleton_node(node):
            if self._base_name(node.GetName()) == target:
                return node
        for i in range(node.GetChildCount()):
            res = self.find_joint_by_exact_name(name, node.GetChild(i))
            if res:
                return res
        return None

    def find_joint_case_insensitive(self, name, node=None):
        if node is None:
            node = self.scene.GetRootNode()
        target = self._base_name(name).lower()
        if self.is_skeleton_node(node):
            if self._base_name(node.GetName()).lower() == target:
                return node
        for i in range(node.GetChildCount()):
            res = self.find_joint_case_insensitive(name, node.GetChild(i))
            if res:
                return res
        return None

    def find_joint_by_name(self, standard_name, node=None):
        """Find joint by standard name, accounting for Mixamo mapping and namespaces."""
        if node is None:
            node = self.scene.GetRootNode()
        search_name = STANDARD_TO_MIXAMO.get(standard_name, standard_name) if self.is_mixamo else standard_name
        j = self.find_joint_by_exact_name(search_name, self.scene.GetRootNode())
        if j:
            return j
        return self.find_joint_case_insensitive(search_name, self.scene.GetRootNode())

    # ------------------ Joint positions ------------------
    def get_world_position(self, node):
        global_transform = node.EvaluateGlobalTransform()
        translation = global_transform.GetT()
        return [float(translation[0]), float(translation[1]), float(translation[2])]

    def extract_joint_positions(self):
        joint_positions = {}
        missing_joints = []
        found_joints = []
        for joint_name in JOINT_ORDER:
            joint_node = self.find_joint_by_name(joint_name)
            if joint_node:
                joint_positions[joint_name] = self.get_world_position(joint_node)
                found_joints.append(joint_name)
                print(f"Found: {joint_name} -> {joint_node.GetName()}")
            else:
                missing_joints.append(joint_name)
                print(f"Missing: {joint_name}")
        print(f"Found {len(found_joints)}/{len(JOINT_ORDER)} joints")
        
        # Create positions array
        positions = [joint_positions.get(j, [0, 0, 0]) for j in JOINT_ORDER]
        positions_array = np.array(positions)
        
        # Create normalized positions
        max_dist = 0
        offset = None
        if len(positions_array) > 0:
            # Center at origin
            if CENTER_ORIGIN:
                offset = positions_array.mean(axis=0)
                positions_array = positions_array - offset
            
            # Normalize scale
            if NORMALIZE_SCALE:
                max_dist = np.max(np.linalg.norm(positions_array, axis=1))
                if max_dist > 0:
                    positions_array = positions_array / max_dist
            
            positions_normalized = positions_array.tolist()
        else:
            positions_normalized = positions

        NORMALIZED_DATA_OUTPUT["offset"]=offset
        NORMALIZED_DATA_OUTPUT["scale"]=max_dist
        
        return {
            "joint_order": JOINT_ORDER,
            "positions": positions,
            "positions_normalized": positions_normalized,
            "scale": max_dist,
            "offset": offset,
            "missing_joints": missing_joints,
            "found_joints": found_joints,
            "naming_convention": "Mixamo" if self.is_mixamo else "Standard",
            "mixamo_mapping_used": STANDARD_TO_MIXAMO if self.is_mixamo else None
        }

    # ------------------ Point Cloud extraction ------------------
    def extract_vertices_from_mesh(self, mesh_node):
        """Extract vertices from a mesh node."""
        mesh = mesh_node.GetMesh()
        if not mesh:
            return []
        
        vertices = []
        control_points = mesh.GetControlPoints()
        
        for i in range(mesh.GetControlPointsCount()):
            point = control_points[i]
            # Transform to world coordinates
            global_transform = mesh_node.EvaluateGlobalTransform()
            world_point = global_transform.MultT(point)
            vertices.append([float(world_point[0]), float(world_point[1]), float(world_point[2])])
        
        return vertices

    def collect_all_vertices(self, node=None):
        """Recursively collect all vertices from mesh nodes in the scene."""
        if node is None:
            node = self.scene.GetRootNode()
        
        vertices = []
        
        # Check if this node has a mesh
        if node.GetMesh():
            mesh_vertices = self.extract_vertices_from_mesh(node)
            vertices.extend(mesh_vertices)
        
        # Recursively process children
        for i in range(node.GetChildCount()):
            child_vertices = self.collect_all_vertices(node.GetChild(i))
            vertices.extend(child_vertices)
        
        return vertices

    def normalize_point_cloud(self, points):
        """Normalize point cloud to unit sphere and center at origin."""
        points = np.array(points)
        
        if len(points) == 0:
            return points
        
        # Center at origin if requested
        if CENTER_ORIGIN:
            centroid = np.mean(points, axis=0)
            points = points - centroid
        
        # Normalize to unit sphere if requested
        if NORMALIZE_SCALE:
            # Find the maximum distance from origin
            distances = np.linalg.norm(points, axis=1)
            max_distance = np.max(distances)
            if max_distance > 0:
                points = points / max_distance
        
        return points

    def sample_point_cloud(self, points, num_points):
        """Sample a fixed number of points from the point cloud."""
        points = np.array(points)
        
        if len(points) == 0:
            # Return zero points if no vertices found
            return np.zeros((num_points, 3))
        
        if len(points) >= num_points:
            # Randomly sample points
            indices = np.random.choice(len(points), num_points, replace=False)
            return points[indices]
        else:
            # Pad with repeated points if we don't have enough
            indices = np.random.choice(len(points), num_points, replace=True)
            return points[indices]

    def extract_point_cloud(self):
        """Extract and process point cloud from the FBX scene."""
        print("Extracting vertices from all meshes...")
        vertices = self.collect_all_vertices()
        
        if not vertices:
            print("Warning: No vertices found in the scene")
            return np.zeros((NUM_POINTS, 3))
        
        print(f"Found {len(vertices)} vertices total")
        
        # Normalize the point cloud
        normalized_points = self.normalize_point_cloud(vertices)
        
        # Sample to fixed number of points
        sampled_points = self.sample_point_cloud(normalized_points, NUM_POINTS)
        
        print(f"Sampled {len(sampled_points)} points for point cloud")
        return sampled_points

    # ------------------ NPZ export ------------------
    def export_point_cloud_npz(self, output_path, point_cloud, joint_data):
        """Export point cloud and joint data to NPZ format."""
        try:
            # Prepare joint positions as numpy arrays
            joint_positions = np.array(joint_data["positions"])
            joint_positions_normalized = np.array(joint_data["positions_normalized"])
            
            # Save to NPZ format
            np.savez_compressed(
                output_path,
                points=point_cloud.astype(np.float32),
                # joint_positions=joint_positions.astype(np.float32), #this puts raw joints in the npz file
                joint_positions_normalized=joint_positions_normalized.astype(np.float32),
                joint_order=joint_data["joint_order"],
                found_joints=joint_data["found_joints"],
                missing_joints=joint_data["missing_joints"],
                naming_convention=joint_data["naming_convention"],
                num_points=NUM_POINTS,
                normalized=NORMALIZE_SCALE,
                centered=CENTER_ORIGIN
            )
            return True
        except Exception as e:
            print(f"Failed to export NPZ: {e}")
            return False

    # ------------------ Per-file process ------------------
    def process_fbx_file(self, fbx_path, output_dir):
        print(f"Processing: {fbx_path}")
        if not self.load_fbx(fbx_path):
            return False
        
        character_name = Path(fbx_path).stem
        
        # Extract joint positions
        joint_data = self.extract_joint_positions()
        
        # Extract point cloud
        point_cloud = self.extract_point_cloud()
        
        # Export point cloud as NPZ
        npz_path = output_dir / f"{character_name}_pointcloud.npz"
        if self.export_point_cloud_npz(npz_path, point_cloud, joint_data):
            print(f"Exported point cloud: {npz_path}")
            print(f"Point cloud shape: {point_cloud.shape}")
            print(f"Point cloud stats: min={point_cloud.min():.3f}, max={point_cloud.max():.3f}")
        else:
            print(f"Failed to export point cloud for {character_name}")
            return False
        
        return True

# ------------------ Batch processing ------------------
def batch_process_fbx(input_dir, output_dir):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        print(f"Input directory does not exist: {input_dir}")
        return
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    fbx_files = list(input_path.glob("*.fbx")) + list(input_path.glob("*.FBX"))
    if not fbx_files:
        print(f"No FBX files found in {input_dir}")
        return
    
    print(f"Found {len(fbx_files)} FBX files")
    print(f"Point cloud settings:")
    print(f"  - Number of points: {NUM_POINTS}")
    print(f"  - Normalize scale: {NORMALIZE_SCALE}")
    print(f"  - Center at origin: {CENTER_ORIGIN}")
    print("-" * 50)
    
    processor = FBXProcessor()
    success_count = 0
    
    for fbx_file in fbx_files:
        try:
            if processor.process_fbx_file(fbx_file, output_path):
                success_count += 1
            print("-" * 50)
        except Exception as e:
            print(f"Error processing {fbx_file}: {e}")
            continue
    
    print(f"Successfully processed {success_count}/{len(fbx_files)} files")

def main():
    print("FBX Point Cloud Processor")
    print("=" * 50)
    print(f"Input folder: {INPUT_DIR}")
    
    output_dir = OUTPUT_DIRS[OUTPUT_DIR_CHOICE]
    dir_name = "train" if OUTPUT_DIR_CHOICE == 0 else "test"
    
    print(f"Output directory: {dir_name} ({output_dir})")
    print("=" * 50)
    
    batch_process_fbx(INPUT_DIR, output_dir)

if __name__ == "__main__":
    main()
