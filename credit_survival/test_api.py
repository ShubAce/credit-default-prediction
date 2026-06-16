import sys
from pathlib import Path
import json

# Ensure src/ is in the import path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from api import load_models, _predict_single, LoanFeatures, _state

async def main():
    print("Loading models...")
    await load_models()
    
    print("\nGlobal state loaded:")
    print("XGBoost loaded:", _state["xgb_model"] is not None)
    print("DeepHit loaded:", _state["dh_model"] is not None)
    print("Features count:", len(_state["feat_cols"]) if _state["feat_cols"] else None)

    # Test sample profile
    example = LoanFeatures(
        AMT_CREDIT=300000.0,
        AMT_ANNUITY=15000.0,
        AMT_INCOME_TOTAL=180000.0,
        AMT_GOODS_PRICE=280000.0,
        EXT_SOURCE_1=0.75,
        EXT_SOURCE_2=0.80,
        EXT_SOURCE_3=0.70,
        DAYS_BIRTH=-14600.0,    # ~40 years old
        DAYS_EMPLOYED=-2000.0,  # ~5.5 years employed
    )
    
    print("\nRunning single prediction...")
    try:
        pred = _predict_single(example)
        print("Success! Prediction output:")
        print(pred.model_dump_json(indent=2))
    except Exception as e:
        print("Failed with error:")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
