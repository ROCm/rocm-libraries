/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2020 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/
#ifndef GUARD_TARGET_PROPERTIES_HPP
#define GUARD_TARGET_PROPERTIES_HPP

#include <miopen/config.hpp>
#include <string>
#include <tuple>
#include <stdexcept>
#include <miopen/stringutils.hpp>

#define WORKAROUND_ISSUE_1204 1 // ROCm may incorrectly report "sramecc-" for gfx900.
#define WORKAROUND_ISSUE_3001 1

namespace miopen {

static inline bool IsTF32Supported(const std::string& device_name)
{
    return device_name == "gfx942" || StartsWith(device_name, "gfx95");
}

// Keep in sync with MIOPEN_CK_USE_OCP_FP8_TARGETS in cmake/MiopenCkCompileDefs.cmake.
static inline bool UsesIeeeExponentBias(const std::string& device_name)
{
    return device_name == "gfx950" || StartsWith(device_name, "gfx117") ||
           StartsWith(device_name, "gfx12");
}

struct Handle;

class TargetProperties
{
    struct xnack_t
    {
        std::string tag;

        xnack_t(const std::string& tag_) : tag(tag_) {}

        auto init(const std::string& raw_name, const std::string&) const
        {
            bool initialized = false;
            bool reported    = false;
            bool enabled     = false;

            auto tag_pos = raw_name.find(tag);
            if(tag_pos != std::string::npos)
            {
                tag_pos += tag.length();
                if(raw_name.length() > tag_pos)
                {
                    reported = true;
                    enabled  = (raw_name[tag_pos] == '+');
                }
            }

            initialized = true;
            return std::make_tuple(initialized, reported, enabled);
        }
    };

    struct sramecc_t
    {
        std::string tag;

        sramecc_t(const std::string& tag_) : tag(tag_) {}

        auto init(const std::string& raw_name, const std::string& dev_name) const
        {
            bool initialized = false;
            bool reported    = false;
            bool enabled     = (dev_name == "gfx906" || dev_name == "gfx908");

#if WORKAROUND_ISSUE_1204
            if(dev_name == "gfx900")
            {
                reported = false;
            }
            else
#endif
            {
                auto tag_pos = raw_name.find(tag);
                if(tag_pos != std::string::npos)
                {
                    tag_pos += tag.length();
                    if(raw_name.length() > tag_pos)
                    {
                        reported = (raw_name[tag_pos] == '+');
                    }
                }
                else
                {
                    reported = enabled;
                }
            }

            initialized = true;
            return std::make_tuple(initialized, reported, enabled);
        }
    };

    template <typename T>
    struct TargetProperty : public T
    {
        bool initialized = false;
        bool reported    = false;
        bool enabled     = false;

        TargetProperty() = default;
        TargetProperty(const std::string& tag_) : T(tag_) {}

        void CheckInit() const
        {
            if(!initialized)
                throw std::runtime_error("Error: not initialized targetProperty " + this->tag);
        }
        bool isReported() const
        {
            CheckInit();
            return reported;
        }
        bool isEnabled() const
        {
            CheckInit();
            return reported && enabled;
        }
        bool isDisabled() const
        {
            CheckInit();
            return !(reported && enabled);
        }

        void init(const std::string& raw_name, const std::string& dev_name)
        {
            std::tie(initialized, reported, enabled) = T::init(raw_name, dev_name);
        }
    };

    struct TargetPropertyXnack : public TargetProperty<xnack_t>
    {
        TargetPropertyXnack() : TargetProperty<xnack_t>(":xnack") {}
    };

    struct TargetPropertySramecc : public TargetProperty<sramecc_t>
    {
        TargetPropertySramecc() : TargetProperty<sramecc_t>(":sramecc") {}
    };

    void InitDbId();

    std::string name;
    std::string dbId;
    std::string systemDbId;
    static const std::size_t MaxWaveScratchSize;
    static const std::size_t MaxLocalMemorySize;

public:
    TargetProperties()                                   = default;
    TargetProperties(const TargetProperties&)            = default;
    TargetProperties& operator=(const TargetProperties&) = default;

    virtual ~TargetProperties() = default;

    TargetPropertyXnack xnack;
    TargetPropertySramecc sramecc;

    virtual const std::string& Name() const { return name; }
    const std::string& DbId() const { return dbId; }
    /// DbId() without a target-variant suffix in the device name ("gfx1250-strict" ->
    /// "gfx1250"): the id the shipped system find-db and perf-db files are named by. User
    /// databases and kernel caches keep DbId(), as a variant's code objects may differ.
    const std::string& SystemDbId() const { return systemDbId; }

    virtual bool isXnackEnabled() const { return xnack.isEnabled(); }

    static std::size_t GetMaxWaveScratchSize() { return MaxWaveScratchSize; }
    static std::size_t GetMaxLocalMemorySize() { return MaxLocalMemorySize; }

    MIOPEN_INTERNALS_EXPORT void Init(const Handle*);
};

// gfx9 consumer APUs (gfx902/gfx909/gfx90c). The hand-written .s conv kernels have
// never been validated on these parts; they also emit a fixed xnack-off code object
// that these APUs' loader rejects, so such kernels cannot run there.
inline bool IsGfx9ConsumerApu(const TargetProperties& target)
{
    const auto& name = target.Name();
    return name == "gfx902" || name == "gfx909" || name == "gfx90c";
}

} // namespace miopen

#endif // GUARD_TARGET_PROPERTIES_HPP
