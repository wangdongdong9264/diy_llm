
import sys
# Add the site-packages to path to make sure we can import the package
sys.path.append('/opt/anaconda3/envs/diy_llm/lib/python3.15/site-packages')

try:
    # Try the new way in the shim
    import tokenizers.trainers
    print("Successfully imported trainers")
    print(f"Trainer: {tokenizers.trainers.Trainer}")
except Exception as e:
    print(f"Failed: {e}")
    import traceback
    traceback.print_exc()
