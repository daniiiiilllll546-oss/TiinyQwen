#pragma once
#include <nlohmann/json.hpp>
#include <string>
namespace tiinyqwen {
inline std::string normalize_effort(const nlohmann::json& j){
 if(j.is_boolean())return j.get<bool>()?"high":"none";
 auto s=j.get<std::string>();
 if(s=="disabled"||s=="off")return "none";
 if(s=="medium"||s=="default"||s=="minimal")return "low";
 if(s=="max")return "xhigh";
 return s;
}
}
