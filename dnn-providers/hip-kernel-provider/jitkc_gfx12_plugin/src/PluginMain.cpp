#include "Engines.hpp"
#include "PluginCommon.hpp"

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_plugin_sdk/EngineManager.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>

#include <array>
#include <memory>

namespace jitkc_plugin
{

class Container
{
public:
    Container()
    {
        _engineManager = std::make_unique<hipdnn_plugin_sdk::EngineManager<Handle, Settings, Context>>();
        // Register in priority order (Wino43 -> DwRowtile -> GroupWmma -> IgemmWmma)
        _engineManager->addEngine(std::make_unique<Wino43Engine>(), Wino43Engine::K_NAME);
        _engineManager->addEngine(std::make_unique<DwRowtileEngine>(), DwRowtileEngine::K_NAME);
        _engineManager->addEngine(std::make_unique<GroupWmmaEngine>(), GroupWmmaEngine::K_NAME);
        _engineManager->addEngine(std::make_unique<IgemmWmmaEngine>(), IgemmWmmaEngine::K_NAME);
    }

    static uint32_t copyEngineIds(int64_t* engineIds, uint32_t maxEngines, uint32_t& numEngines)
    {
        static const std::array<int64_t, 4> K_IDS = {
            hipdnn_data_sdk::utilities::engineNameToId(Wino43Engine::K_NAME),
            hipdnn_data_sdk::utilities::engineNameToId(DwRowtileEngine::K_NAME),
            hipdnn_data_sdk::utilities::engineNameToId(GroupWmmaEngine::K_NAME),
            hipdnn_data_sdk::utilities::engineNameToId(IgemmWmmaEngine::K_NAME),
        };
        if(maxEngines == 0)
        {
            numEngines = static_cast<uint32_t>(K_IDS.size());
            return static_cast<uint32_t>(K_IDS.size());
        }
        uint32_t count = (maxEngines < K_IDS.size()) ? maxEngines : static_cast<uint32_t>(K_IDS.size());
        for(uint32_t i = 0; i < count; ++i)
            engineIds[i] = K_IDS[i];
        numEngines = count;
        return static_cast<uint32_t>(K_IDS.size());
    }

    static hipdnnPluginStatus_t getEngineName(int64_t engineId, const char** name)
    {
        if(!name)
            return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
        if(engineId == hipdnn_data_sdk::utilities::engineNameToId(Wino43Engine::K_NAME))
        {
            *name = Wino43Engine::K_NAME;
            return HIPDNN_PLUGIN_STATUS_SUCCESS;
        }
        if(engineId == hipdnn_data_sdk::utilities::engineNameToId(DwRowtileEngine::K_NAME))
        {
            *name = DwRowtileEngine::K_NAME;
            return HIPDNN_PLUGIN_STATUS_SUCCESS;
        }
        if(engineId == hipdnn_data_sdk::utilities::engineNameToId(GroupWmmaEngine::K_NAME))
        {
            *name = GroupWmmaEngine::K_NAME;
            return HIPDNN_PLUGIN_STATUS_SUCCESS;
        }
        if(engineId == hipdnn_data_sdk::utilities::engineNameToId(IgemmWmmaEngine::K_NAME))
        {
            *name = IgemmWmmaEngine::K_NAME;
            return HIPDNN_PLUGIN_STATUS_SUCCESS;
        }
        return HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE;
    }

    hipdnn_plugin_sdk::EngineManager<Handle, Settings, Context>& getEngineManager()
    {
        return *_engineManager;
    }

private:
    std::unique_ptr<hipdnn_plugin_sdk::EngineManager<Handle, Settings, Context>> _engineManager;
};

hipdnn_plugin_sdk::EngineManager<Handle, Settings, Context>& Handle::getEngineManager() const
{
    return container->getEngineManager();
}

} // namespace jitkc_plugin

using namespace jitkc_plugin;

#define HIPDNN_PLUGIN_NAME "jitkc_gfx12_engine_plugin"
#define HIPDNN_PLUGIN_VERSION "1.0.0"
#define HIPDNN_PLUGIN_API_VERSION "1.4.0"
#define HIPDNN_PLUGIN_CONTAINER_TYPE Container
#define HIPDNN_PLUGIN_HANDLE_TYPE Handle
#define HIPDNN_PLUGIN_CONTEXT_TYPE Context

#include <hipdnn_plugin_sdk/EnginePluginImpl.inl>
