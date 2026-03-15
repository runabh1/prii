import h5py
import json

def fix_h5_file(file_path):
    print(f"Attempting to fix {file_path} for Keras 3 compatibility...")
    try:
        with h5py.File(file_path, 'r+') as f:
            if 'model_config' in f.attrs:
                raw_config = f.attrs['model_config']
                if isinstance(raw_config, bytes):
                    raw_config = raw_config.decode('utf-8')
                config = json.loads(raw_config)
                
                # Recursively remove quantization_config
                def remove_quantization_config(obj):
                    if isinstance(obj, dict):
                        if 'quantization_config' in obj:
                            # print(f"Removing quantization_config from {obj.get('name', 'unknown')}")
                            del obj['quantization_config']
                        for k, v in obj.items():
                            remove_quantization_config(v)
                    elif isinstance(obj, list):
                        for item in obj:
                            remove_quantization_config(item)

                remove_quantization_config(config)
                f.attrs['model_config'] = json.dumps(config).encode('utf-8')
                print("Successfully patched model_config.")
                return True
            else:
                print("No model_config found in attributes.")
                return False
    except Exception as e:
        print(f"Error fixing file: {e}")
        return False

if __name__ == "__main__":
    fix_h5_file("ants_bees_classifier.h5")
