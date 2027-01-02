use featrs::feature_selection::select_kbest::{FClassif, SelectKBest};
use featrs::pipeline::{CachedPipeline, DataFrameTransformer, Pipeline};
use featrs::preprocessing::encoder::OneHotEncoder;
use featrs::preprocessing::normalizer::Normalizer;
use featrs::preprocessing::scaler::StandardScaler;

#[test]
fn transformers_are_send_and_sync() {
    fn assert_send_sync<T: ?Sized + Send + Sync>() {}
    fn assert_transformer<T: DataFrameTransformer>() {}
    assert_send_sync::<dyn DataFrameTransformer>();
    assert_send_sync::<Pipeline>();
    assert_send_sync::<CachedPipeline>();
    #[cfg(feature = "lazy")]
    {
        use featrs::pipeline::{LazyPipeline, LazyTransformer};

        assert_send_sync::<LazyPipeline>();
        assert_send_sync::<Box<dyn LazyTransformer>>();
    }
    assert_send_sync::<StandardScaler>();
    assert_send_sync::<OneHotEncoder>();
    assert_send_sync::<Normalizer>();
    assert_send_sync::<SelectKBest>();
    assert_send_sync::<FClassif>();
    assert_transformer::<CachedPipeline>();
    assert_transformer::<StandardScaler>();
    assert_transformer::<OneHotEncoder>();
    assert_transformer::<Normalizer>();
}
