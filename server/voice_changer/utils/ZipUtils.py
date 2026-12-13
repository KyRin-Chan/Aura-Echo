import os
import shutil
import zipfile
from pathlib import Path
from typing import Optional, Tuple, Set, List, Dict, Any
import logging
import re
import urllib.parse

logger = logging.getLogger(__name__)

MAX_ZIP_FILES = 2000
MAX_TOTAL_UNCOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024
MAX_COMPRESSION_RATIO = 100
RATIO_CHECK_THRESHOLD = 1024 * 1024

def sanitize_filename(filename: str) -> str:
    """
    Sanitizes a filename to ensure it only contains ASCII alphanumeric characters,
    underscores, hyphens, and dots.
    If the name becomes empty, uses a default based on extension.
    """
    if not filename:
        return ""
    try:
        filename = urllib.parse.unquote(filename)
    except Exception:
        pass
        
    base, ext = os.path.splitext(filename)
    
    # Replace spaces with underscores
    base = base.replace(' ', '_')
    # Keep only alphanumeric, hyphens, underscores, dots
    sanitized_base = re.sub(r'[^a-zA-Z0-9_\-.]', '', base)
    
    # If the sanitized base name is empty, fallback to a default
    if not sanitized_base:
        if ext.lower() in ('.index',):
            sanitized_base = "index"
        elif ext.lower() in ('.onnx',):
            sanitized_base = "model"
        elif ext.lower() in ('.pth', '.pt', '.safetensors'):
            sanitized_base = "model"
        else:
            sanitized_base = "file"
            
    sanitized_ext = re.sub(r'[^a-zA-Z0-9.]', '', ext)
    
    return f"{sanitized_base}{sanitized_ext}"

class FileUtils:
    """Utility class for file operations including ZIP handling."""
    
    @staticmethod
    def extract_zip(
        zip_path: str, 
        extract_to: str, 
        allowed_model_extensions: Optional[Set[str]] = None,
        allowed_index_extensions: Optional[Set[str]] = None
    ) -> Dict[str, Any]:
        """
        Extract zip file and return information about extracted files.
        
        Args:
            zip_path: Path to the ZIP file
            extract_to: Directory to extract files to
            allowed_model_extensions: Set of allowed model file extensions
            allowed_index_extensions: Set of allowed index file extensions
            
        Returns:
            Dict containing information about extracted files
        """
        model_exts = allowed_model_extensions or {'.pth', '.pt', '.safetensors', '.onnx'}
        index_exts = allowed_index_extensions or {'.index'}
        
        result = {
            'success': False,
            'model_file': None,
            'index_file': None,
            'files': [],
            'error': None
        }
        
        try:
            if not os.path.exists(zip_path) or not zipfile.is_zipfile(zip_path):
                result['error'] = "Invalid or missing ZIP file"
                return result
                
            written_paths = []
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                infos = zip_ref.infolist()
                if len(infos) > MAX_ZIP_FILES:
                    result['error'] = f"ZIP contains too many files ({len(infos)} > {MAX_ZIP_FILES})"
                    return result
                claimed_total = sum(info.file_size for info in infos)
                if claimed_total > MAX_TOTAL_UNCOMPRESSED_BYTES:
                    result['error'] = "ZIP exceeds maximum uncompressed size"
                    return result
                for info in infos:
                    if info.file_size > RATIO_CHECK_THRESHOLD and (
                        info.compress_size == 0 or info.file_size > info.compress_size * MAX_COMPRESSION_RATIO
                    ):
                        result['error'] = f"ZIP member has excessive compression ratio: {info.filename}"
                        return result
                
                # Find all model and index files recursively
                model_files = []
                index_files = []
                
                info_by_name = {}
                for info in infos:
                    file = info.filename
                    info_by_name.setdefault(file, info)
                    # Skip directories
                    if file.endswith('/') or file.endswith('\\'):
                        continue
                        
                    file_lower = file.lower()
                    if any(file_lower.endswith(ext) for ext in model_exts):
                        model_files.append(file)
                    elif any(file_lower.endswith(ext) for ext in index_exts):
                        index_files.append(file)
                
                if not model_files:
                    result['error'] = "No valid model file found in ZIP archive"
                    return result
                
                # If multiple model files found, prefer files in root directory or with shorter paths
                if len(model_files) > 1:
                    # Sort by path depth (shallow first) and then alphabetically
                    model_files.sort(key=lambda x: (x.count('/') + x.count('\\'), x.lower()))
                    # Keep only the first (best) model file
                    model_files = [model_files[0]]
                
                # Get all files to extract (model file + all index files)
                files_to_extract = model_files + index_files
                
                # Create target directory if it doesn't exist
                os.makedirs(extract_to, exist_ok=True)
                
                # Extract files
                extracted_files = []
                extracted_total = 0
                real_extract_to = os.path.realpath(extract_to)
                for file in files_to_extract:
                    dest_path = None
                    try:
                        member_info = info_by_name[file]
                        parts = re.split(r'[/\\]', file)
                        if os.path.isabs(file) or os.path.splitdrive(file)[0] or any(p == '..' for p in parts):
                            raise ValueError(f"Unsafe ZIP member path: {file}")
                        sanitized_parts = [sanitize_filename(p) if p else '' for p in parts]
                        sanitized_file = '/'.join(p for p in sanitized_parts if p)
                        dest_path = os.path.join(extract_to, sanitized_file)
                        real_dest = os.path.realpath(dest_path)
                        if os.path.commonpath([real_extract_to, real_dest]) != real_extract_to or real_dest == real_extract_to:
                            raise ValueError(f"ZIP member escapes extraction directory: {file}")
                        
                        # Create subdirectories if needed
                        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                        
                        if os.path.exists(dest_path):
                            os.remove(dest_path)
                        with zip_ref.open(member_info, 'r') as source, open(dest_path, 'wb') as target:
                            while True:
                                chunk = source.read(1024 * 1024)
                                if not chunk:
                                    break
                                extracted_total += len(chunk)
                                if extracted_total > MAX_TOTAL_UNCOMPRESSED_BYTES:
                                    raise ValueError("ZIP exceeds maximum uncompressed size while extracting")
                                target.write(chunk)
                        written_paths.append(dest_path)
                        
                        # Update result with file info
                        file_lower = sanitized_file.lower()
                        if any(file_lower.endswith(ext) for ext in model_exts):
                            # Store relative path from ZIP root
                            result['model_file'] = sanitized_file
                            logger.info(f"Found model file: {sanitized_file}")
                        elif any(file_lower.endswith(ext) for ext in index_exts):
                            # Only update index file if not already set or if this one is in a more specific path
                            if result['index_file'] is None or sanitized_file.count('/') + sanitized_file.count('\\') < result['index_file'].count('/') + result['index_file'].count('\\'):
                                result['index_file'] = sanitized_file
                                logger.info(f"Found index file: {sanitized_file}")
                        
                        extracted_files.append(sanitized_file)
                        logger.debug(f"Extracted: {sanitized_file}")
                        
                        # If this is the model file, ensure it's in the root of the extraction directory
                        if any(file_lower.endswith(ext) for ext in model_exts) and ('/' in sanitized_file or '\\' in sanitized_file):
                            # Move the model file to the root of the extraction directory
                            base_name = os.path.basename(sanitized_file)
                            sanitized_base_name = sanitize_filename(base_name)
                            root_dest = os.path.join(extract_to, sanitized_base_name)
                            if os.path.exists(root_dest):
                                os.remove(root_dest)
                            shutil.move(dest_path, root_dest)
                            result['model_file'] = sanitized_base_name
                            logger.info(f"Moved model file to root: {sanitized_base_name}")
                    except Exception as e:
                        logger.warning(f"Failed to extract {file}: {str(e)}")
                        if dest_path and os.path.isfile(dest_path):
                            try:
                                os.remove(dest_path)
                            except OSError:
                                pass
                        if isinstance(e, ValueError) and ("Unsafe ZIP" in str(e) or "escapes extraction" in str(e) or "maximum uncompressed" in str(e)):
                            for written_path in written_paths:
                                try:
                                    if os.path.isfile(written_path):
                                        os.remove(written_path)
                                except OSError:
                                    pass
                            result['error'] = str(e)
                            return result
                
                if not result['model_file']:
                    result['error'] = "No valid model file found in ZIP archive"
                    return result
                
                result['success'] = True
                result['files'] = extracted_files
                
        except zipfile.BadZipFile:
            result['error'] = "Invalid or corrupted ZIP file"
        except Exception as e:
            result['error'] = f"Failed to extract ZIP file: {str(e)}"
            logger.exception("Error extracting ZIP file")
        return result
    
    @staticmethod
    def find_first_file(directory: str, extensions: Set[str]) -> Optional[str]:
        """Find the first file in directory with one of the given extensions."""
        if not os.path.isdir(directory):
            return None
            
        for root, _, files in os.walk(directory):
            for file in files:
                if any(file.lower().endswith(ext) for ext in extensions):
                    return os.path.join(root, file)
        return None
    
    @staticmethod
    def safe_remove(path: str) -> bool:
        """Safely remove a file or directory."""
        try:
            if os.path.isfile(path):
                os.remove(path)
            elif os.path.isdir(path):
                shutil.rmtree(path)
            return True
        except Exception as e:
            logger.warning(f"Failed to remove {path}: {str(e)}")
            return False
    
    @staticmethod
    def ensure_directory(path: str) -> bool:
        """Ensure a directory exists, creating it if necessary."""
        try:
            os.makedirs(path, exist_ok=True)
            return True
        except Exception as e:
            logger.error(f"Failed to create directory {path}: {str(e)}")
            return False
